import json
import math
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from simpletuner.helpers.configuration.cmd_args import get_argument_parser
from simpletuner.helpers.configuration.json_file import normalize_args
from simpletuner.helpers.data_backend.factory import FactoryRegistry
from simpletuner.helpers.data_backend.records import validate_record_datasets
from simpletuner.helpers.models.clef2.model import Clef2
from simpletuner.helpers.models.qwen4.model import Qwen4, next_token_loss
from simpletuner.helpers.training.autoregressive import AutoregressiveEvaluation, TextStreamer, TextValidation
from simpletuner.helpers.training.evaluation import ModelEvaluator, TextModelEvaluator
from simpletuner.helpers.training.state_tracker import StateTracker
from simpletuner.helpers.training.trainer import Trainer
from simpletuner.helpers.training.validation import ValidationPreviewer, iter_eval_batches
from simpletuner.simpletuner_sdk.server.services.callback_events import CallbackEvent
from simpletuner.simpletuner_sdk.server.services.callback_presenter import CallbackPresenter


class AutoregressiveValidationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.accelerator = SimpleNamespace(
            is_main_process=True,
            is_local_main_process=False,
            device=torch.device("cpu"),
            autocast=nullcontext,
            wait_for_everyone=Mock(),
        )
        self.args = SimpleNamespace(
            model_family="qwen4",
            eval_dataset_id=["dev", "other"],
            evaluation_type="text",
            eval_dataset_pooling=False,
            train_batch_size=2,
            seed=17,
            pretrained_model_name_or_path="tiny",
            tokenizer_max_length=128,
            revision=None,
            num_eval_images=3,
            eval_steps_interval=None,
            eval_epoch_interval=0.5,
            num_update_steps_per_epoch=2,
            validation_disable=False,
            validation_preview=True,
            validation_preview_steps=1,
            validation_num_inference_steps=4,
            output_dir=str(self.root),
            gradient_accumulation_steps=1,
            validation_step_interval=1,
        )
        self.enterContext(patch.object(StateTracker, "get_args", return_value=self.args))
        self.enterContext(patch.object(StateTracker, "get_accelerator", return_value=self.accelerator))
        self.enterContext(patch.object(StateTracker, "datasets", {}))
        self.enterContext(patch.object(StateTracker, "own_dataset_resource"))
        self.enterContext(patch.object(StateTracker, "get_webhook_handler", return_value=None))
        self.enterContext(patch.object(StateTracker, "get_global_step", return_value=1))
        self.enterContext(patch.object(StateTracker, "get_global_resume_step", return_value=0))
        self.events = []
        self.args._validation_preview_callback = lambda structured_data, **kwargs: self.events.append(structured_data)
        self.model = object.__new__(Qwen4)
        self.model.accelerator = self.accelerator
        self.model.config = self.args
        self.component = torch.nn.Linear(2, 3)
        self.model.get_trained_component = Mock(return_value=self.component)
        self.model.tokenizer = SimpleNamespace(eos_token_id=0, decode=lambda ids: bytes(ids).decode(errors="replace"))
        self.trainer = object.__new__(Trainer)
        self.trainer.accelerator = self.accelerator
        self.trainer.config = self.args
        self.trainer.model = self.model
        self.trainer.validation_prompt_metadata = None

    def backend(self, name, count):
        folder = self.root / name
        folder.mkdir()
        (folder / "records.jsonl").write_text("".join(json.dumps({"text": str(i)}) + "\n" for i in range(count)))
        return dict(id=name, instance_data_dir=str(folder), type="local", dataset_type="text", repeats=2, shuffle=True)

    def register(self, *backends):
        registry = object.__new__(FactoryRegistry)
        registry.args = self.args
        registry.accelerator = self.accelerator
        registry.datasets = {}
        for backend in backends:
            registry._configure_record_backend(backend)

    def test_multiple_ids_are_held_out_before_shuffling_repeats_and_step_counting(self):
        parsed = get_argument_parser().parse_args(
            normalize_args(
                {
                    "eval_dataset_id": self.args.eval_dataset_id,
                    "model_family": "qwen4",
                    "model_type": "lora",
                    "output_dir": "output",
                    "optimizer": "torch-adamw",
                    "data_backend_config": "datasets.json",
                }
            )
        )
        self.assertEqual(parsed.eval_dataset_id, ["dev", "other"])
        backends = [self.backend("dev", 5), self.backend("train", 4), self.backend("other", 1)]
        validate_record_datasets(backends, "qwen4", parsed.eval_dataset_id)
        self.register(*backends)
        self.assertEqual(list(self.trainer._registered_training_datasets()), ["train"])
        self.assertEqual(list(self.trainer._training_datasets()), ["train"])
        for _ in range(2):
            batches = [batch["records"] for batch in iter_eval_batches()]
            self.assertEqual(batches, [[{"text": "0"}, {"text": "1"}], [{"text": "2"}], [{"text": "0"}]])
        self.assertEqual(StateTracker.get_dataset("train").sampler.fetched_state()["cursor"], 0)

    def test_bad_holdouts_cannot_silently_train_on_validation_records(self):
        records = [self.backend("dev", 1), dict(self.backend("other", 1), disabled=True)]
        for name in ["typo", "other", "dev"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                validate_record_datasets(records, "qwen4", name)
        with self.assertRaisesRegex(ValueError, "eval_dataset_id"):
            self.trainer.init_validations()

    def test_chunked_evaluator_matches_dense_shifted_loss_and_masked_accuracy(self):
        generator = torch.Generator().manual_seed(4)
        states = torch.randn(2, 161, 6, generator=generator)
        weight = torch.randn(23, 6, generator=generator)
        labels = torch.randint(0, 23, (2, 161), generator=generator)
        labels[0, :32] = labels[1, 67:] = -100
        logits = states[:, :-1] @ weight.T
        targets = labels[:, 1:]
        expected = torch.nn.functional.cross_entropy(logits.transpose(1, 2), targets, reduction="sum")
        score = ModelEvaluator.from_config(self.args)
        self.assertIsInstance(score, TextModelEvaluator)
        loss, correct = next_token_loss(states, weight, labels, score)
        torch.testing.assert_close(loss, expected)
        self.assertEqual(correct.item(), (logits.argmax(-1) == targets).sum().item())
        torch.testing.assert_close(loss / targets.ne(-100).sum(), next_token_loss(states, weight, labels))

    def test_decisions_score_held_out_records_without_prompt_generation(self):
        self.args.model_family = "clef2"
        self.args.evaluation_type = "none"
        self.trainer.model = model = object.__new__(Clef2)
        model.get_trained_component = self.model.get_trained_component
        row = dict(state="New order", questions={"rush": {"type": "noul"}}, targets={"rush": True})
        backend = self.backend("dev", 3)
        backend["dataset_type"] = "decision"
        (self.root / "dev" / "records.jsonl").write_text((json.dumps(row) + "\n") * 3)
        self.register(backend)
        self.trainer.init_validation_prompts()
        self.trainer.init_validations()
        self.assertIsNone(self.trainer.validation)
        question = SimpleNamespace(question_id="rush", option_ids=("false", "true"))
        record = SimpleNamespace(questions=[question])
        self.trainer.prepare_batch = lambda batch: dict(batch, records=[record] * len(batch["records"]))

        def predict(batch):
            self.assertFalse(self.component.training)
            self.assertFalse(torch.is_grad_enabled())
            count = len(batch["records"])
            scores = torch.tensor([0.0, 1.0]) if count == 2 else torch.tensor([1.0, 0.0])
            return {"logits": [[scores]] * count}

        model.model_predict = predict
        metrics = self.trainer.evaluation.generate_tracker_table(self.trainer._execute_eval_loss())
        self.assertTrue(self.component.training)
        self.assertEqual(metrics["eval/records/pooled"], 3)
        self.assertAlmostEqual(metrics["eval/decision_accuracy/dev"], 2 / 3)
        self.assertAlmostEqual(metrics["loss/val/pooled"], math.log1p(math.exp(-1)) + 1 / 3, places=6)
        self.assertNotIn("eval/perplexity/dev", metrics)
        self.args.evaluation_type = "text"
        with self.assertRaisesRegex(ValueError, "evaluation_type"):
            self.trainer.init_validations()

    def test_scheduled_eval_pools_by_token_and_restores_training_and_rng(self):
        self.register(self.backend("dev", 3), self.backend("other", 1))
        self.trainer.init_validations()
        evaluation = self.trainer.evaluation
        self.assertIsNone(self.trainer.validation)
        self.assertIsInstance(evaluation, AutoregressiveEvaluation)
        self.assertTrue(evaluation.would_evaluate(dict(global_step=1, current_epoch=1, global_resume_step=0)))
        self.trainer.prepare_batch = lambda x: x
        sizes = iter([(6, 3, 2), (2, 1, 1), (8, 8, 3)])

        def score(batch, evaluator):
            self.assertFalse(self.component.training)
            self.assertFalse(torch.is_grad_enabled())
            self.assertIsInstance(evaluator, TextModelEvaluator)
            torch.rand(5)
            return next(sizes)

        self.model.evaluate_tokens = score
        state = torch.get_rng_state()
        totals = self.trainer._execute_eval_loss()
        self.assertTrue(self.component.training)
        torch.testing.assert_close(torch.get_rng_state(), state)
        metrics = evaluation.generate_tracker_table(totals)
        self.assertEqual(metrics["loss/val/dev"], 2.0)
        self.assertEqual(metrics["loss/val/pooled"], 16 / 12)
        self.assertEqual(metrics["eval/token_accuracy/pooled"], 0.5)
        self.assertAlmostEqual(metrics["eval/perplexity/pooled"], math.exp(16 / 12))
        self.args.eval_dataset_pooling = True
        self.assertNotIn("loss/val/dev", evaluation.generate_tracker_table(totals))

    def test_loss_only_and_disable_switches(self):
        self.register(self.backend("dev", 1))
        self.args.evaluation_type = "none"
        self.trainer.init_validations()
        self.trainer.prepare_batch = lambda batch: {"labels": torch.tensor([[1, -100, 2, 3]])}
        self.model.model_predict = Mock(return_value={"loss": torch.tensor(1.5)})
        totals = self.trainer._execute_eval_loss()
        self.assertEqual(totals, {"dev": (3.0, 2, 0)})
        self.assertEqual(
            self.trainer.evaluation.generate_tracker_table(totals), {"loss/val/dev": 1.5, "loss/val/pooled": 1.5}
        )
        self.args.eval_loss_disable = True
        self.trainer.init_validations()
        self.assertIsNone(self.trainer.evaluation)
        self.args.evaluation_type = "clip"
        with self.assertRaisesRegex(ValueError, "language"):
            self.trainer.init_validations()

    def test_stream_suppresses_prompt_buffers_utf8_and_finishes_on_eos(self):
        preview = ValidationPreviewer(self.model, self.accelerator, self.args)
        stream = TextStreamer(preview, "Question", "intermediary", Mock())
        stream.put(torch.tensor([[21, 23]]))
        for token in "é!".encode():
            stream.put(torch.tensor([token]))
        stream.put(torch.tensor([0]))
        stream.end()
        self.assertEqual([e["data"]["delta"] for e in self.events], ["é", "!", ""])
        self.assertEqual([t for e in self.events for t in e["data"]["token_ids"]], [195, 169, 33, 0])
        channel, payload = CallbackPresenter.to_sse(CallbackEvent.from_message(self.events[-1]))
        self.assertEqual(channel, "callback:validation")
        self.assertEqual(payload["type"], "validation.text")
        self.assertEqual(payload["data"]["text"], "é!")
        self.assertTrue(payload["data"]["done"])
        self.assertEqual(payload["data"]["finish_reason"], "stop")

    def test_text_eta_reuses_completed_prompts_and_clears_on_failure(self):
        validation = TextValidation(self.accelerator, self.model, self.args, [SimpleNamespace(prompt="Hello")])
        self.model.generate_validation_text = Mock()
        with (
            patch.object(StateTracker, "get_webhook_handler") as get_webhook,
            patch("simpletuner.helpers.training.validation.time") as clock,
        ):
            clock.monotonic.side_effect = [0, 12, 300, 312]
            validation.run_validations(force_evaluation=True)
            with (
                patch.object(Path, "write_text", side_effect=OSError("disk full")),
                self.assertRaisesRegex(OSError, "disk full"),
            ):
                validation.run_validations(force_evaluation=True)
        start, end, complete, restart, _, failure = get_webhook.return_value.send_lifecycle_stage.call_args_list
        self.assertIsNone(start.kwargs["eta_seconds"])
        self.assertEqual(end.kwargs["progress_metrics"], {"prompts_completed": 1, "prompts_total": 1})
        self.assertEqual(complete.args[-1], "completed")
        self.assertEqual(restart.kwargs["eta_seconds"], 12)
        self.assertEqual(failure.args[-1], "failed")

    def test_text_generation_interval_final_artifact_and_exception_cleanup(self):
        self.args.validation_preview_steps = 3
        validation = TextValidation(self.accelerator, self.model, self.args, [SimpleNamespace(prompt="Hello")])

        def generate(prompt, stream, limit):
            self.assertEqual(prompt, "Hello")
            self.assertFalse(self.component.training)
            stream.put(torch.tensor([[1, 2]]))
            for token in b"test"[:limit]:
                stream.put(torch.tensor([token]))
            stream.end()

        self.model.generate_validation_text = generate
        sampled = Mock()
        validation.run_validations(step=1, on_samples_generated=sampled)
        sampled.assert_called_once_with(1)
        self.assertTrue(self.component.training)
        self.assertEqual([e["data"]["delta"] for e in self.events[:-1]], ["t", "es", "t"])
        self.assertEqual(self.events[-2]["data"]["finish_reason"], "length")
        samples = json.loads((self.root / "validation_text/1-intermediary.json").read_text())
        self.assertEqual(samples, self.events[-1]["data"]["samples"])
        self.assertEqual(samples[0]["text"], "test")
        self.model.generate_validation_text = Mock(side_effect=RuntimeError("abort"))
        validation.run_validations(validation_type="final", force_evaluation=True, skip_execution=True)
        self.model.generate_validation_text.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "abort"):
            validation.run_validations(force_evaluation=True, on_samples_generated=sampled)
        sampled.assert_called_once_with(1)
        self.assertTrue(self.component.training)
