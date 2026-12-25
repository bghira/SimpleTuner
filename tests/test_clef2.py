import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from peft import LoraConfig
from PIL import Image
from safetensors.torch import load_file, save_file

from simpletuner.helpers.data_backend.config import create_backend_config
from simpletuner.helpers.data_backend.config_rules import _validate_dataloader_specific
from simpletuner.helpers.data_backend.records import RecordDataset, parse_record, validate_record_datasets
from simpletuner.helpers.models.clef2 import model as clef
from simpletuner.helpers.models.clef2.disk_use_estimator import DiskUseEstimator
from simpletuner.helpers.models.qwen4.model import Qwen4Base
from simpletuner.helpers.models.registry import ModelRegistry
from simpletuner.helpers.training.explorative_modeling import ExplorativeModelingConfig
from simpletuner.simpletuner_sdk.server.routes import datasets as routes
from simpletuner.simpletuner_sdk.server.services.dataset_plan import compute_validations
from simpletuner.simpletuner_sdk.server.services.field_registry_wrapper import lazy_field_registry
from simpletuner.simpletuner_sdk.server.services.field_service import FieldFormat, FieldService
from tests.test_qwen4_context_parallel import _model as tiny_qwen4


class DecisionDataTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = dict(id="tickets", instance_data_dir=str(self.root), dataset_type="decision", type="local")
        self.row = {
            "state": {"ticket": "Disk full"},
            "questions": {
                "route": {"type": "choice", "criteria": {"storage": "Disk", "compute": "GPU"}},
                "urgent": {"type": "noul"},
                "severity": {"type": "score", "criteria": ["low", "high"]},
            },
            "targets": {"route": "storage", "urgent": False, "severity": 0},
        }
        self.path = self.root / "cases.jsonl"
        self.path.write_text("\n" + json.dumps(self.row) + "\n")

    def dataset(self):
        return RecordDataset(self.config, model_source=clef.REPO, revision=clef.REVISION, max_length=4096)

    def test_label_mapping_and_partial_supervision(self):
        folder = self.root / "more"
        folder.mkdir()
        (folder / "extra.jsonl").write_text(json.dumps(dict(self.row, targets={"urgent": True})))
        batch = self.dataset()[(1, 0)]
        self.assertEqual(batch["targets"], [{"urgent": "true"}, {"route": "storage", "urgent": "false", "severity": "0"}])
        for record in batch["records"]:
            self.assertNotIn("targets", record)
            self.assertEqual(record["state"], self.row["state"])

    def test_invalid_row_reports_file_and_line(self):
        for targets in (
            {},
            {"unknown": True},
            {"severity": True},
            {"severity": 2},
            {"urgent": 0},
            {"route": "other"},
            {"route": None},
        ):
            with self.subTest(targets=targets):
                self.path.write_text("\n" + json.dumps(dict(self.row, targets=targets)))
                with self.assertRaisesRegex(ValueError, "cases.jsonl:2:"):
                    self.dataset()

    def test_parquet_partial_questions_and_targets(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        partial = dict(self.row, questions={"urgent": {"type": "noul"}}, targets={"urgent": False})
        table = pa.Table.from_pylist([self.row, partial, dict(self.row, targets={"severity": 0})])
        self.config["record_file"] = "cases.parquet"
        pq.write_table(table, self.root / self.config["record_file"])
        dataset = self.dataset()
        self.addCleanup(dataset.close)
        batch = dataset[(1, 2)]
        self.assertEqual(batch["targets"], [{"urgent": "false"}, {"severity": "0"}])
        self.assertEqual(batch["records"][0]["questions"], partial["questions"])
        self.assertEqual(set(batch["records"][1]["questions"]), set(self.row["questions"]))

    def test_json_array_preserves_null_state(self):
        self.config["record_file"] = "cases.json"
        (self.root / self.config["record_file"]).write_text(json.dumps([dict(self.row, state=None)]))
        dataset = self.dataset()
        self.addCleanup(dataset.close)
        self.assertIsNone(dataset[(0,)]["records"][0]["state"])

    def test_selected_file_and_media_use_shared_record_loader(self):
        Image.new("RGB", (16, 16), "red").save(self.root / "case.png")
        row = dict(self.row, images=["case.png"], targets={"route": "compute"})
        (self.root / "selected.json").write_text(json.dumps([row]))
        self.config["record_file"] = "selected.json"
        dataset = self.dataset()
        self.addCleanup(dataset.close)
        batch = dataset[(0,)]
        self.assertEqual(batch["records"][0]["images"][0].getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(batch["targets"], [{"route": "compute"}])

    def test_hold_out_decisions_only(self):
        enabled = [self.config, dict(self.config, id="dev")]
        self.assertTrue(validate_record_datasets(enabled, "clef2", "dev"))
        with self.assertRaisesRegex(ValueError, "at least one"):
            validate_record_datasets(enabled, "clef2", ["tickets", "dev"])
        with self.assertRaisesRegex(ValueError, "eval_dataset_id"):
            validate_record_datasets(enabled, "clef2", "absent")
        with self.assertRaisesRegex(ValueError, "supervised"):
            validate_record_datasets([dict(self.config, is_regularisation_data=True)], "clef2")
        with self.assertRaisesRegex(ValueError, "matching"):
            validate_record_datasets(enabled, "qwen4")

    def test_invalid_input_schema(self):
        for changes in (
            {"images": ["x"]},
            {"questions": {}},
            {"questions": {"urgent": {"type": "text"}}},
            {"questions": {"urgent": {"type": "choice", "criteria": {"one": "only"}}}},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                parse_record(
                    json.dumps(dict(self.row, targets={"urgent": True}, **changes)), kind="decision", root=self.root
                )
        self.path.write_text(" ")
        with self.assertRaisesRegex(ValueError, "no records"):
            self.dataset()

    def test_validation_and_config_without_media_defaults(self):
        settings = create_backend_config(self.config, {"train_batch_size": 2})
        settings.validate({})
        self.assertEqual(settings.config["train_batch_size"], 2)
        self.assertTrue(settings.config["shuffle"])
        self.assertEqual(compute_validations([self.config], model_family="clef2"), [])
        self.assertEqual(_validate_dataloader_specific({"datasets": [self.config], "model_family": "clef2"}), [])
        self.assertEqual(routes._ensure_text_embed_dataset([self.config]), [self.config])
        for extra, family in (
            ([self.config], "flux"),
            ([], "clef2"),
            ([self.config, {"dataset_type": "image"}], "clef2"),
            ([dict(self.config, type="aws")], "clef2"),
            ([dict(self.config, train_batch_size=[2, 3])], "clef2"),
            ([dict(self.config, disabled=True)], "clef2"),
        ):
            with self.subTest(extra=extra, family=family), self.assertRaises(ValueError):
                validate_record_datasets(extra, family)

    def test_preview_shows_labels_without_state(self):
        with patch.object(routes, "_dataset_browse_scope", return_value=(str(self.root), False)):
            result = routes.preview_record(str(self.root), "decision")
            self.assertEqual(result["questions"][1], {"id": "urgent", "type": "noul", "target": "false"})
            self.assertNotIn("Disk full", json.dumps(result))

    def test_disk_budget_counts_only_the_trainable_component(self):
        shapes = [
            ("model.language_model.layers.0.self_attn.q_proj.weight", (64, 64)),
            ("model.visual.layers.0.self_attn.q_proj.weight", (64, 64)),
            ("mtp.layers.0.self_attn.q_proj.weight", (64, 64)),
            ("lm_head.weight", (128, 64)),
            ("out_proj.weight", (32, 64)),
            ("out_proj.bias", (32,)),
        ]
        estimator = DiskUseEstimator(dict(model_type="full", max_train_steps=10, checkpoint_step_interval=5))
        count = estimator.trainable_parameters(clef.Clef2, shapes)
        self.assertEqual(count, 32 * 65)
        estimate = estimator.outputs(113 * 10**9, count, [])
        self.assertEqual(estimate["mode"], "Decision head")
        self.assertEqual(estimate["output_peak_bytes"], 2 * estimate["checkpoint_bytes"] + count * 2)
        estimator = DiskUseEstimator(dict(model_type="lora", lora_rank=4))
        self.assertEqual(estimator.trainable_parameters(clef.Clef2, shapes), 128 * 4)


class JointHead(torch.nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.proj = torch.nn.Linear(hidden_size, 2)

    def forward(self, hidden, ids, mask, records, output_weights):
        states = hidden * mask.unsqueeze(-1) + output_weights[ids]
        return [[scores] for scores in self.proj(states.mean(1))]


class ClefTrainingTests(unittest.TestCase):
    def setUp(self):
        self.model = object.__new__(clef.Clef2)
        self.model.accelerator = SimpleNamespace(device=torch.device("cpu"), unwrap_model=lambda model, **kwargs: model)
        self.model.vae = self.model.text_encoders = None
        self.model.xm_config = ExplorativeModelingConfig.from_config({})
        self.model.config = SimpleNamespace(
            model_family="clef2",
            model_type="full",
            lora_type="standard",
            quantize_via="pipeline",
            musubi_blocks_to_swap=0,
            gradient_checkpointing=True,
            gradient_checkpointing_interval=None,
            is_quantized=False,
            train_text_encoder=False,
            controlnet=False,
            distillation_method=None,
            fsdp_enable=False,
            base_model_precision="no_change",
            quantization_config=None,
            tokenizer_max_length=512,
            trust_remote_code=True,
            pretrained_model_name_or_path=clef.REPO,
            revision=None,
            weight_dtype=torch.float32,
        )

    def test_registry_and_training_mode(self):
        self.assertIs(ModelRegistry.get("clef2"), clef.Clef2)
        self.assertFalse(self.model.uses_noise_schedule())
        self.model.check_user_config()
        self.assertEqual(self.model.config.revision, clef.REVISION)
        self.assertIsInstance(self.model, Qwen4Base)
        self.model.config.model_type = "lora"
        self.model.check_user_config()
        self.model.config.model_type = "full"
        for attr, value in (
            ("trust_remote_code", False),
            ("trust_remote_code", "false"),
            ("model_type", "unknown"),
            ("fsdp_enable", True),
            ("base_model_precision", "int8"),
            ("distillation_method", "anyflow2"),
        ):
            with self.subTest(attr=attr), patch.object(self.model.config, attr, value), self.assertRaises(ValueError):
                self.model.load_model()

    def test_decoder_settings_require_adapter_training(self):
        for field, value in (
            ("context_parallel_size", 2),
            ("qwen4_keep_indexed_layers", 1),
            ("gradient_checkpointing_interval", 2),
        ):
            with self.subTest(field=field), patch.object(self.model.config, field, value, create=True):
                with self.assertRaisesRegex(ValueError, "backbone adapters"):
                    self.model.check_user_config()
                with patch.object(self.model.config, "model_type", "lora"):
                    self.model.check_user_config()

    def test_release_requires_consent_and_honours_an_explicit_revision(self):
        with patch("simpletuner.helpers.models.qwen4.model.snapshot_download", return_value="release") as download:
            self.model.config.trust_remote_code = False
            with self.assertRaisesRegex(ValueError, "trust_remote_code"):
                self.model.load_model()
            download.assert_not_called()
            self.model.config.trust_remote_code = True
            self.assertEqual(self.model.resolve_source(), Path("release"))
            download.assert_called_once_with(clef.REPO, revision=clef.REVISION)
            self.model.config.revision = "selected-revision"
            self.model.resolve_source()
            download.assert_called_with(clef.REPO, revision="selected-revision")

    def test_incomplete_decoder_fails_before_training(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        backbone = tiny_qwen4()
        weights = backbone.state_dict()
        missing = next(key for key in weights if key.startswith("model.language_model.layers."))
        del weights[missing]
        backbone.save_pretrained(root, state_dict=weights)
        processor = SimpleNamespace(tokenizer=Mock())
        with patch("simpletuner.helpers.models.qwen4.model.load_processor", return_value=(processor, None)):
            with self.assertRaisesRegex(RuntimeError, "Incomplete Clef-2 backbone") as raised:
                self.model._load_backbone(root)
        self.assertIn(missing, str(raised.exception))

    def test_per_record_loss_uses_option_ids_and_skips_unlabelled_questions(self):
        question = SimpleNamespace(question_id="route", option_ids=("compute", "storage"))
        urgent = SimpleNamespace(question_id="urgent", option_ids=("true", "false"))
        record = SimpleNamespace(questions=[question, urgent])
        scores = [torch.tensor([0.0, 2.0], requires_grad=True) for _ in range(4)]
        loss, metrics = clef.decision_loss(
            [record, record], [{"route": "storage"}, {"route": "compute", "urgent": "true"}], [scores[:2], scores[2:]]
        )
        self.assertAlmostEqual(loss.item(), 1.126928, places=5)
        self.assertEqual(metrics["decision/accuracy"], 0.5)
        loss.backward()
        self.assertIsNone(scores[1].grad)
        self.assertLess(scores[0].grad[1], 0)
        self.assertGreater(scores[3].grad[1], 0)

    def test_joint_decisions_exclude_scheduled_sampling(self):
        self.model.config.scheduled_sampling_max_step_offset = 1
        with self.assertRaisesRegex(ValueError, "scheduled sampling"):
            self.model.check_user_config()
        fields = [field for field in lazy_field_registry.get_all_fields() if field.name.startswith("scheduled_sampling_")]
        service = FieldService()
        self.assertTrue(service.convert_fields(fields, FieldFormat.API, {"model_family": "flux"}))
        self.assertEqual(service.convert_fields(fields, FieldFormat.API, {"model_family": "clef2"}), [])

    def test_training_fields_follow_the_component(self):
        fields = [
            field
            for field in lazy_field_registry.get_all_fields()
            if field.name
            in {"qwen4_keep_indexed_layers", "context_parallel_size", "tokenizer_max_length", "validation_prompt"}
        ]
        for mode in ("full", "lora"):
            config = {"model_family": "clef2", "model_type": mode}
            options = FieldService().convert_fields(fields, FieldFormat.API, config)
            names = {field["name"] for field in options}
            self.assertIn("tokenizer_max_length", names)
            self.assertNotIn("validation_prompt", names)
            self.assertEqual("qwen4_keep_indexed_layers" in names, mode == "lora")
            self.assertEqual("context_parallel_size" in names, mode == "lora")

    def load_release(self, mode):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model.config.model_type = mode
        self.model.config.pretrained_model_name_or_path = str(root)
        tiny_qwen4().save_pretrained(root)
        (root / "joint_head_config.json").write_text(json.dumps({"hidden_size": 64}))
        save_file(JointHead(64).state_dict(), root / "joint_head.safetensors")
        question = SimpleNamespace(question_id="route", option_ids=("b", "a"))
        encode = Mock(return_value=SimpleNamespace(questions=[question]))
        ids = torch.arange(3, 12).unsqueeze(0)
        collate = Mock(
            side_effect=lambda rows, pad, device: dict(
                input_ids=ids, attention_mask=torch.ones_like(ids), records=rows, media={}
            )
        )
        release = {
            "joint_schema_model.encode_record": encode,
            "joint_schema_model.collate_records": collate,
            "joint_schema_model.JointSchemaHead": JointHead,
        }
        processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))
        with (
            patch.object(clef, "get_class_from_dynamic_module", side_effect=lambda name, *a, **kw: release[name]),
            patch("simpletuner.helpers.models.qwen4.model.load_processor", return_value=(processor, None)),
        ):
            self.model.load_model()
        self.model.freeze_components()
        record = {"state": "Case", "questions": {"route": {"type": "choice", "criteria": {"a": "A", "b": "B"}}}}
        batch = self.model.prepare_batch(dict(records=[record], targets=[{"route": "a"}], data_backend_id="tickets"), {})
        encode.assert_called_once_with(processor.tokenizer, record, max_length=512, processor=processor)
        return root, batch

    def step(self, batch):
        trainable = self.model.get_trained_component()
        trainable.train()
        trainable.enable_gradient_checkpointing()
        weights = [p for p in trainable.parameters() if p.requires_grad]
        before = [p.detach().clone() for p in weights]
        optimizer = torch.optim.SGD(weights, lr=0.01)
        backbone = self.model.get_offload_component()
        with patch.object(backbone.lm_head, "forward", side_effect=AssertionError("Unexpected vocabulary projection")):
            output = self.model.model_predict(batch)
            loss, _ = self.model.loss_with_logs(batch, output)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
        optimizer.step()
        self.assertTrue(any(not torch.equal(x, y) for x, y in zip(before, weights, strict=True)))

    def test_head_step_checkpoint_and_native_export(self):
        root, batch = self.load_release("full")
        self.assertIs(self.model.get_offload_component(), self.model.backbone)
        self.step(batch)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in self.model.backbone.parameters()))
        head = self.model.model
        restored = type(head).from_config(head.config)
        restored.load_state_dict(head.state_dict(), strict=True)
        export = root / "export"
        self.model.get_pipeline().save_pretrained(export)
        self.assertEqual({p.name for p in export.iterdir()}, {"joint_head.safetensors", "joint_head_config.json"})
        native = JointHead(**json.loads((export / "joint_head_config.json").read_text()))
        native.load_state_dict(load_file(export / "joint_head.safetensors"), strict=True)
        torch.testing.assert_close(native.state_dict(), restored.state_dict())

    def test_adapter_step_backpropagates_through_frozen_head(self):
        _, batch = self.load_release("lora")
        backbone = self.model.model
        backbone.add_adapter(
            LoraConfig(
                r=4,
                lora_alpha=4,
                target_modules=self.model.DEFAULT_LORA_TARGET,
                exclude_modules=self.model.DEFAULT_LORA_EXCLUDE_TARGETS,
            )
        )
        self.assertIs(self.model.get_offload_component(), backbone)
        self.step(batch)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in self.model.head.parameters()))
        for name, param in backbone.named_parameters():
            if param.requires_grad:
                self.assertIn("lora_", name)
                self.assertNotIn("visual", name)
        with self.assertRaisesRegex(ValueError, "adapter"):
            self.model.get_pipeline()
