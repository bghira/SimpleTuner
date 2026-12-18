import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from fastapi import HTTPException
from PIL import Image

from simpletuner.helpers.data_backend.caption_sampler import RecordSampler
from simpletuner.helpers.data_backend.config import create_backend_config
from simpletuner.helpers.data_backend.config_rules import _validate_dataloader_specific
from simpletuner.helpers.data_backend.records import RecordDataset, parse_record, validate_record_datasets
from simpletuner.helpers.models.qwen4 import model as qwen
from simpletuner.helpers.models.registry import ModelRegistry
from simpletuner.helpers.training.explorative_modeling import ExplorativeModelingConfig
from simpletuner.simpletuner_sdk.server.routes import datasets as routes
from simpletuner.simpletuner_sdk.server.services.dataset_plan import compute_validations


class TextDataTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = dict(id="tickets", instance_data_dir=str(self.root), dataset_type="text", type="local")
        self.row = {"prompt": "Disk full", "completion": "Check storage"}
        self.path = self.root / "cases.jsonl"
        self.path.write_text("\n" + json.dumps(self.row) + "\n")

    def dataset(self):
        return RecordDataset(self.config, model_source=qwen.REPO, revision=qwen.REVISION, max_length=4096)

    def test_text_and_chat_schema(self):
        def parse(row):
            return parse_record(json.dumps(row), kind="text", root=self.root)

        self.assertEqual(parse({"text": "article"}), {"text": "article"})
        messages = parse(self.row)["messages"]
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
        chat = {"messages": [{"role": "system", "content": "Ask"}, *messages, *messages]}
        self.assertEqual(parse(chat), chat)
        for row in (
            {},
            {"text": " "},
            {"text": "a", **self.row},
            {"prompt": "Why?"},
            {"completion": "skip"},
            {"messages": messages[:-1]},
            {"messages": messages[::-1]},
            {"messages": [*messages, *messages[1:]]},
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                parse(row)

    def test_media_are_relative_to_dataset_and_part_of_resume_identity(self):
        assets = self.root / "assets"
        assets.mkdir()
        Image.new("RGB", (20, 20), "green").save(assets / "receipt.png")
        video = assets / "clip.mp4"
        video.write_bytes(b"decoded by the processor")
        row = dict(self.row, images=["assets/receipt.png"], videos=["assets/clip.mp4"], media_kwargs={"num_frames": 4})
        shard = self.root / "shards"
        shard.mkdir()
        (shard / "more.jsonl").write_text(json.dumps(row))
        dataset = self.dataset()
        plain, mixed = dataset[(0, 1)]["records"]
        self.assertNotIn("images", plain)
        self.assertEqual(mixed["images"][0].getpixel((0, 0)), (0, 128, 0))
        self.assertEqual(mixed["videos"], [str(video.resolve())])
        self.assertEqual(mixed["media_kwargs"], {"num_frames": 4, "fps": None})
        self.assertNotIn("targets", mixed)
        video.write_bytes(b"changed")
        self.assertNotEqual(dataset.revision, self.dataset().revision)

    def test_invalid_media_is_rejected_before_processing(self):
        (self.root / "clip.mp4").touch()
        (self.root / "link.mp4").symlink_to(self.root / "clip.mp4")
        for invalid in (
            {"images": "clip.mp4"},
            {"images": ["clip.mp4"]},
            {"images": ["missing.png"]},
            {"videos": ["link.mp4"]},
            {"videos": ["../clip.mp4"]},
            {"videos": ["/clip.mp4"]},
            {"videos": ["https://example.org/clip.mp4"]},
            {"videos": [".private/clip.mp4"]},
            {"videos": ["clip.mp4"], "media_kwargs": {"input_ids": [1]}},
            {"videos": ["clip.mp4"], "media_kwargs": {"num_frames": 0}},
            {"videos": ["clip.mp4"], "media_kwargs": {"num_frames": 3, "videos_kwargs": {"fps": 2}}},
            {"media_kwargs": {"fps": 2}},
        ):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "cases.jsonl:1"):
                self.path.write_text(json.dumps(dict(self.row, **invalid)))
                self.dataset()

    def test_media_preview_returns_counts_without_source_paths(self):
        (self.root / "page.png").touch()
        (self.root / "clip.mp4").touch()
        self.path.write_text(json.dumps(dict(self.row, images=["page.png", "page.png"], videos=["clip.mp4"])))
        with patch.object(routes, "_dataset_browse_scope", return_value=(str(self.root), False)):
            result = routes.preview_record(str(self.root), "text")
            self.assertEqual((result["images"], result["videos"]), (2, 1))
            self.assertNotIn("page.png", json.dumps(result))
            (self.root / "clip.mp4").unlink()
            with self.assertRaises(HTTPException) as error:
                routes.preview_record(str(self.root), "text")
            self.assertEqual(error.exception.status_code, 422)

    def test_changed_records_cannot_resume(self):
        sampler = RecordSampler("tickets", self.dataset(), None, 1)
        next(iter(sampler))
        state = str(self.root / "state.json")
        sampler.save_state(state)
        self.path.write_text(json.dumps(dict(self.row, completion="Purge logs")))
        with self.assertRaisesRegex(ValueError, "records_sha256"):
            RecordSampler("tickets", self.dataset(), None, 1).load_states(state)

    def test_validation_and_config_without_media_defaults(self):
        settings = create_backend_config(self.config, {"train_batch_size": 2})
        settings.validate({})
        self.assertEqual(settings.config["train_batch_size"], 2)
        self.assertTrue(settings.config["shuffle"])
        self.assertEqual(compute_validations([self.config], model_family="qwen4"), [])
        self.assertEqual(_validate_dataloader_specific({"datasets": [self.config], "model_family": "qwen4"}), [])
        self.assertEqual(routes._ensure_text_embed_dataset([self.config]), [self.config])
        for extra, family in (
            ([self.config], "flux"),
            ([], "qwen4"),
            ([self.config, {"dataset_type": "image"}], "qwen4"),
            ([dict(self.config, type="aws")], "qwen4"),
            ([dict(self.config, train_batch_size=[2, 3])], "qwen4"),
            ([dict(self.config, disabled=True)], "qwen4"),
        ):
            with self.subTest(extra=extra, family=family), self.assertRaises(ValueError):
                validate_record_datasets(extra, family)

    def test_preview_is_scoped_to_dataset_root(self):
        folder = self.root / "allowed"
        folder.mkdir()
        (folder / "link.jsonl").symlink_to(self.path)
        with patch.object(routes, "_dataset_browse_scope", return_value=(str(folder), False)):
            with self.assertRaises(HTTPException) as error:
                routes.preview_record(str(self.root), "text")
            self.assertEqual(error.exception.status_code, 403)
            with self.assertRaises(HTTPException) as error:
                routes.preview_record(str(folder), "text")
            self.assertEqual(error.exception.status_code, 422)
            (folder / "tickets.jsonl").write_text(self.path.read_text())
            result = routes.preview_record(str(folder), "text")
            self.assertEqual(result["responses"], 1)
            self.assertNotIn("Disk full", json.dumps(result))


class QwenTrainingTests(unittest.TestCase):
    def setUp(self):
        self.model = object.__new__(qwen.Qwen4)
        self.model.accelerator = SimpleNamespace(device=torch.device("cpu"))
        self.model.xm_config = ExplorativeModelingConfig.from_config({})
        self.model.config = SimpleNamespace(
            model_type="lora",
            lora_type="standard",
            train_text_encoder=False,
            controlnet=False,
            distillation_method=None,
            fsdp_enable=False,
            base_model_precision="no_change",
            quantization_config=None,
            tokenizer_max_length=512,
            trust_remote_code=True,
            pretrained_model_name_or_path=qwen.REPO,
            revision=None,
            weight_dtype=torch.float32,
        )

    def test_registry_and_training_mode(self):
        self.assertIs(ModelRegistry.get("qwen4"), qwen.Qwen4)
        self.assertFalse(self.model.uses_noise_schedule())
        self.model.check_user_config()
        self.assertEqual(self.model.config.revision, qwen.REVISION)
        self.assertTrue(self.model.config.validation_disable)
        for attr, value in (
            ("trust_remote_code", False),
            ("trust_remote_code", "false"),
            ("model_type", "full"),
            ("fsdp_enable", True),
            ("base_model_precision", "int8"),
            ("distillation_method", "anyflow2"),
        ):
            with self.subTest(attr=attr), patch.object(self.model.config, attr, value), self.assertRaises(ValueError):
                self.model.load_model()

    def test_disk_estimate_counts_only_attention_adapters(self):
        from simpletuner.helpers.models.qwen4.disk_use_estimator import DiskUseEstimator

        estimator = DiskUseEstimator({"model_type": "lora", "lora_rank": 4})
        tensors = [("model.language_model.layers.0.self_attn.q_proj.weight", (32, 64)), ("lm_head.weight", (250000, 64))]
        self.assertEqual(estimator.trainable_parameters(qwen.Qwen4, tensors), 384)
        self.assertEqual(estimator.latent_bytes({}) + estimator.text_bytes({}), 0)
        self.assertEqual(Path(estimator.model_subfolder(qwen.Qwen4)), Path("model.safetensors").parent)

    def test_shifted_loss_matches_cross_entropy_and_ignores_prompts(self):
        hidden = torch.randn(2, 5, 4, requires_grad=True)
        weight = torch.randn(19, 4)
        labels = torch.tensor([[-100, -100, 2, 3, -100], [1, 2, 3, 4, 5]])
        expected = torch.nn.functional.cross_entropy((hidden[:, :-1] @ weight.T).flatten(0, 1), labels[:, 1:].flatten())
        loss = qwen.next_token_loss(hidden, weight, labels)
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(torch.autograd.grad(loss, hidden)[0], torch.autograd.grad(expected, hidden)[0])

    def test_visual_expansion_and_padding_keep_assistant_targets_aligned(self):
        processor = Mock()
        processor.tokenizer.pad_token_id = 0
        processor.tokenizer.eos_token_id = 7
        processor.tokenizer.tokenize_segment.return_value = [6]
        encoder = Mock()
        encoder.render_tokens_and_labels.return_value = ([1, 2, 3, 4, 5], [-100, -100, 3, -100, 5])

        def process(*, input_ids, images, **kwargs):
            ids = torch.tensor([[1, 9, 9, 2, 3, 4, 5] if images else input_ids])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "mm_token_type_ids": torch.zeros_like(ids)}

        processor.side_effect = process
        chat = {
            "images": ["example"],
            "messages": [{"role": "user", "content": "Read"}, {"role": "assistant", "content": "Yes"}],
        }
        one = qwen.encode_record(chat, encoder, processor, 7)
        two = qwen.encode_record({"text": "Test"}, encoder, processor, 7)
        inputs = qwen.collate_records([one, two], 0, "cpu")
        self.assertEqual(
            inputs["labels"].tolist(), [[-100, -100, -100, -100, 3, -100, 5], [6, 7, -100, -100, -100, -100, -100]]
        )
        self.assertEqual(inputs["attention_mask"][1].sum().item(), 2)
        self.assertEqual(chat["messages"][0]["content"], "Read")
        with self.assertRaisesRegex(ValueError, "tokenizer_max_length"):
            qwen.encode_record(chat, encoder, processor, 6)
