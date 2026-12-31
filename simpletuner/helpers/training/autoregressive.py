"""Held-out record scoring and incremental text validation."""

import json
import logging
import math
import random
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from simpletuner.helpers.training.state_tracker import StateTracker
from simpletuner.helpers.training.validation import (
    Evaluation,
    Validation,
    ValidationAbortedException,
    ValidationPreviewer,
    ValidationPromptProgress,
    iter_eval_batches,
    reset_eval_datasets,
)

logger = logging.getLogger(__name__)


@contextmanager
def evaluation_mode(model, accelerator):
    component = model.get_trained_component(unwrap_model=True)
    training = component.training
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    device = accelerator.device
    mps_state = torch.mps.get_rng_state() if device.type == "mps" else None
    try:
        component.eval()
        with (
            torch.random.fork_rng(devices=[device] if device.type == "cuda" else []),
            torch.no_grad(),
            accelerator.autocast(),
        ):
            yield
    finally:
        component.train(training)
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        if mps_state is not None:
            torch.mps.set_rng_state(mps_state)


class RecordEvaluation(Evaluation):
    """Score held-out records without a diffusion timestep schedule."""

    def __init__(self, accelerator):
        super().__init__(accelerator)
        if not StateTracker.get_datasets("eval"):
            raise ValueError("Scheduled evaluation needs a held-out dataset. Set eval_dataset_id.")

    def execute_eval(self, model, prepare_batch):
        if not self.accelerator.is_main_process:
            return {}
        totals = {}
        with evaluation_mode(model, self.accelerator):
            reset_eval_datasets()
            for name in StateTracker.get_datasets("eval"):
                loss_sum = count = correct = 0
                for batch in iter_eval_batches(name):
                    loss, size, hits = self.score_batch(model, prepare_batch(batch))
                    loss_sum += loss
                    count += size
                    if hits is not None:
                        correct += hits
                if count == 0:
                    raise ValueError(f"Evaluation dataset {name!r} has no supervised targets.")
                totals[name] = (loss_sum, count, correct)
        return totals

    def generate_tracker_table(self, all_accumulated_losses):
        if not all_accumulated_losses:
            return {}
        totals = all_accumulated_losses
        pooled = tuple(map(sum, zip(*totals.values())))
        groups = {} if self.config.eval_dataset_pooling else dict(totals)
        groups["pooled"] = pooled
        metrics = {}
        for name, (loss_sum, count, correct) in groups.items():
            loss = loss_sum / count
            metrics[f"loss/val/{name}"] = loss
            metrics.update(self.extra_metrics(name, loss, count, correct))
        logger.info("Held-out evaluation at step %s: %s", StateTracker.get_global_step(), metrics)
        return metrics


class AutoregressiveEvaluation(RecordEvaluation):
    title = "Next-token evaluation"

    def __init__(self, accelerator, evaluator):
        super().__init__(accelerator)
        self.evaluator = evaluator

    def score_batch(self, model, batch):
        return model.evaluate_tokens(batch, self.evaluator)

    def extra_metrics(self, name, loss, count, correct):
        if self.evaluator is None:
            return {}
        return {
            f"eval/tokens/{name}": count,
            f"eval/perplexity/{name}": math.exp(loss),
            f"eval/token_accuracy/{name}": correct / count,
        }


class DecisionEvaluation(RecordEvaluation):
    title = "Decision evaluation"

    def score_batch(self, model, batch):
        loss, logs = model.loss_with_logs(batch, model.model_predict(batch))
        count = len(batch["records"])
        return loss.item() * count, count, logs["decision/accuracy"].item() * count

    def extra_metrics(self, name, loss, count, correct):
        return {f"eval/records/{name}": count, f"eval/decision_accuracy/{name}": correct / count}


class TextStreamer:
    """Transformers streamer for one generated completion. Never echo the prompt as a delta."""

    def __init__(self, preview, prompt, validation_type, check_abort):
        self.preview = preview
        self.check_abort = check_abort
        self.tokenizer = preview.model.tokenizer
        self.prompt_pending = True
        self.tokens = []
        self.text = ""
        self.sent = 0
        self.metadata = {
            "stream_id": uuid4().hex,
            "prompt": prompt,
            "validation_type": validation_type,
            "global_step": StateTracker.get_global_step(),
            "total_steps": preview.config.validation_num_inference_steps,
        }

    def put(self, value):
        self.check_abort()
        if self.prompt_pending:
            self.prompt_pending = False
            return
        self.tokens.append(value.item())
        if self.preview.enabled and self.preview._should_emit_for_step(len(self.tokens) - 1):
            self._emit(done=False)

    def end(self):
        self._emit(done=True)

    def _emit(self, done):
        eos = bool(self.tokens) and self.tokens[-1] == self.tokenizer.eos_token_id
        delta = self.tokenizer.decode(self.tokens[self.sent : -1 if eos else None])
        # A single token can end partway through a UTF-8 character.
        if not done and (eos or delta.endswith("\ufffd")):
            return
        data = {
            **self.metadata,
            "step": len(self.tokens),
            "delta": delta,
            "token_ids": self.tokens[self.sent :],
            "done": done,
            "finish_reason": ("stop" if eos else "length") if done else None,
        }
        self.text += delta
        self.sent = len(self.tokens)
        if done:
            data["text"] = self.text
        if self.preview.enabled:
            self.preview.send_preview({"type": "validation.text", "title": "Text validation", "data": data})


class TextValidation(Validation):
    """Share validation scheduling with media generation, without creating a diffusion pipeline."""

    def __init__(self, accelerator, model, args, prompts):
        self.accelerator = accelerator
        self.model = model
        self.config = args
        self.validation_prompt_metadata = prompts
        self.validation_images = self.validation_audios = None
        self._epoch_validations_completed = set()
        self._pending_epoch_validation = None
        self.deepspeed = False
        self.preview = ValidationPreviewer(model, accelerator, args)

    def _use_distributed_validation(self):
        return False

    def run_validations(
        self,
        step=0,
        validation_type="intermediary",
        force_evaluation=False,
        skip_execution=False,
        epoch_end=False,
        on_samples_generated=None,
    ):
        if (
            skip_execution
            or not self.accelerator.is_main_process
            or not (force_evaluation or self.would_validate(step, validation_type, epoch_end=epoch_end))
        ):
            return self
        self._update_state()
        output_dir = Path(self.config.output_dir) / "validation_text"
        output_dir.mkdir(exist_ok=True, parents=True)
        samples = []
        webhook = StateTracker.get_webhook_handler()
        prompts = self.validation_prompt_metadata
        if webhook:
            progress = ValidationPromptProgress(webhook, len(prompts), self._prompt_durations)
            prompts = progress.track(prompts)
        try:
            with evaluation_mode(self.model, self.accelerator):
                for entry in prompts:
                    self._check_abort()
                    stream = TextStreamer(self.preview, entry.prompt, validation_type, self._check_abort)
                    self.model.generate_validation_text(entry.prompt, stream, self.config.validation_num_inference_steps)
                    samples.append({"prompt": entry.prompt, "text": stream.text, "tokens": len(stream.tokens)})
            path = output_dir / f"{self.global_step}-{validation_type}.json"
            path.write_text(json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8")
            logger.info("Saved %d text validation samples to %s", len(samples), path)
            self.preview.send_preview(
                {
                    "type": "training.validation",
                    "title": "Text validation complete",
                    "message": f"Generated {len(samples)} text sample(s) at step {self.global_step}",
                    "data": {"global_step": self.global_step, "samples": samples},
                }
            )
        except Exception as error:
            if webhook:
                status = "cancelled" if isinstance(error, ValidationAbortedException) else "failed"
                webhook.send_lifecycle_stage("validation", "Running Validation", status)
            raise
        if webhook:
            webhook.send_lifecycle_stage("validation", "Running Validation", "completed")
        if self._pending_epoch_validation is not None:
            self._epoch_validations_completed.add(self._pending_epoch_validation)
            self._pending_epoch_validation = None
        if samples and on_samples_generated:
            on_samples_generated(self.global_step)
        return self
