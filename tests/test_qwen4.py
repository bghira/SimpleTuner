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

    def test_common_supervised_formats(self):
        def parse(row):
            return parse_record(json.dumps(row), kind="text", root=self.root)

        messages = parse(self.row)["messages"]
        share = [{"from": "human", "value": "Disk full"}, {"from": "gpt", "value": "Check storage"}]
        for row in (
            {"instruction": "Disk full", "input": "", "output": "Check storage"},
            {"conversations": share},
            {"conversations": messages},
            {"prompt": messages[:1], "completion": messages[1:]},
        ):
            self.assertEqual(parse(row)["messages"], messages)
        alpaca = parse(dict(system="Help", instruction="Diagnose", input="Disk full", output="OK"))
        self.assertEqual(alpaca["messages"][1]["content"], "Diagnose\n\nDisk full")
        for invalid in (
            {"instruction": "Read", "input": "missing output"},
            {"prompt": [], "completion": messages},
            {"prompt": messages[:1], "completion": []},
            {"messages": messages, "chosen": "x", "rejected": "y"},
            {"conversations": [{"from": "invalid", "value": "wrong role"}]},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse(invalid)

    def test_tool_call_order_and_multiturn_local_media(self):
        user = {"role": "user", "content": "What?"}
        call = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "t", "type": "function", "function": {"name": "find", "arguments": "{}"}}],
        }
        output = {"role": "tool", "content": "42", "tool_call_id": "t"}
        answer = {"role": "assistant", "content": "OK"}
        tools = [{"type": "function", "function": {"name": "find"}}]
        media = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "img.png"}}]}
        Image.new("RGB", (20, 20), "blue").save(self.root / "img.png")
        row = dict(tools=tools, messages=[user, call, output, answer, media, answer])
        self.path.write_text(json.dumps(row))
        result = self.dataset()[(0,)]["records"][0]
        self.assertEqual(result["tools"], tools)
        self.assertEqual(result["messages"][-2]["content"], [{"type": "image"}])
        self.assertEqual(result["images"][0].getpixel((0, 0)), (0, 0, 255))
        for invalid in (
            dict(messages=[user, output, answer]),
            dict(messages=[user, call, dict(output, tool_call_id="x"), answer]),
            dict(messages=[user, call, answer]),
            dict(messages=[user, dict(answer, tool_calls=[{}])]),
            dict(messages=[media, answer], images=["img.png"]),
            dict(messages=[dict(user, content=[{"type": "image", "image": "../outside.png"}]), answer]),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_record(json.dumps(invalid), kind="text", root=self.root)

    def test_table_file_preview_and_random_access_match(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        rows = [dict(instruction="First", output="Yes"), dict(instruction="Next", output="No")]
        (self.root / "train.json").write_text(json.dumps(rows))
        (self.root / "train.csv").write_text('instruction,output\n"First",Yes\nNext,No\n')
        pq.write_table(pa.Table.from_pylist(rows), self.root / "train.parquet")
        for name in ("train.json", "train.csv", "train.parquet"):
            with (
                self.subTest(name=name),
                patch.object(routes, "_dataset_browse_scope", return_value=(str(self.root), False)),
            ):
                self.config["record_file"] = name
                preview = routes.preview_record(str(self.root), "text", name)
                self.assertEqual(preview["format"], "Alpaca")
                dataset = self.dataset()
                self.addCleanup(dataset.close)
                self.assertEqual(len(dataset), 2)
                batch = dataset[(1, 0, 1)]["records"]
                self.assertEqual([row["messages"][-1]["content"] for row in batch], ["No", "Yes", "No"])
        (self.root / "link.json").symlink_to(self.root / "train.json")
        for name in ("link.json", "../train.json", "/tmp/source.json", ".hidden.csv", "other.txt", "missing.csv"):
            self.config["record_file"] = name
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.dataset()

    def test_qwen4_context_field_does_not_change_caption_limits(self):
        from simpletuner.simpletuner_sdk.server.services.field_registry import field_registry

        validate = field_registry.validate_field_value
        for family in ("flux", "qwen4", "flux"):
            self.assertEqual(bool(validate("tokenizer_max_length", 65536, {"model_family": family})), family != "qwen4")
            self.assertEqual(bool(validate("num_eval_images", 64, {"model_family": family})), family != "qwen4")
        for value in (1, 1048577):
            self.assertTrue(validate("tokenizer_max_length", value, {"--model_family": "qwen4"}))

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
            model_family="qwen4",
            model_type="lora",
            lora_type="standard",
            is_quantized=False,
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
        self.assertFalse(getattr(self.model.config, "validation_disable", False))
        for attr, value in (
            ("trust_remote_code", False),
            ("trust_remote_code", "false"),
            ("model_type", "full"),
            ("fsdp_enable", True),
            ("base_model_precision", "int8"),
            ("quantization_config", {"bits": 4}),
            ("distillation_method", "anyflow2"),
        ):
            with self.subTest(attr=attr), patch.object(self.model.config, attr, value), self.assertRaises(ValueError):
                self.model.load_model()

    def test_training_restores_cublas_reductions_on_error(self):
        matmul = SimpleNamespace(
            allow_bf16_reduced_precision_reduction=True, allow_bf16_reduced_precision_reduction_split_k=False
        )
        self.model.accelerator.device = torch.device("cuda")
        with patch.object(torch.version, "cuda", "13.2"), patch.object(torch.backends.cuda, "matmul", matmul):
            with self.assertRaisesRegex(RuntimeError, "cancelled"), self.model.training_step_context():
                self.assertEqual(matmul.allow_bf16_reduced_precision_reduction, (False, False))
                raise RuntimeError("cancelled")
            self.assertEqual(matmul.allow_bf16_reduced_precision_reduction, (True, False))

    def test_context_parallel_rotation(self):
        self.model.config.context_parallel_size = 2
        self.model.check_user_config()
        self.model.config.context_parallel_comm_strategy = "alltoall"
        with self.assertRaisesRegex(ValueError, "allgather"):
            self.model.check_user_config()

    def test_checkpoint_tokenizer_does_not_require_generation_dependencies(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("sys.modules", {"xgrammar": None}):
            path = Path(directory)
            (path / "processing_qwen4.py").write_text(
                """from typing import TYPE_CHECKING
from .encoding_qwen4 import Qwen4ChatEncoder
if TYPE_CHECKING:
    from .tokenization_qwen4 import Qwen4Tokenizer

class Qwen4VLProcessor:
    @classmethod
    def from_pretrained(cls, path, *, tokenizer, local_files_only):
        processor = cls()
        processor.tokenizer = tokenizer
        return processor
"""
            )
            (path / "tokenization_qwen4.py").write_text(
                """class Qwen4Tokenizer:
    @classmethod
    def from_pretrained(cls, path, *, local_files_only):
        return cls()

    def init_xgrammar(self):
        from xgrammar import TokenizerInfo
        return TokenizerInfo
"""
            )
            (path / "encoding_qwen4.py").write_text(
                "class Qwen4ChatEncoder:\n    def __init__(self, tokenizer):\n        self.tokenizer = tokenizer\n"
            )
            processor, encoder = qwen.load_processor(path)
            self.assertIs(processor.tokenizer, encoder.tokenizer)

    def test_decoder_checkpoint_scopes_and_segment_replay(self):
        from transformers import PretrainedConfig, PreTrainedModel
        from transformers.modeling_layers import GradientCheckpointingLayer

        from simpletuner.helpers.models.qwen4.checkpointing import Qwen4Checkpointing
        from simpletuner.helpers.training import offloaded_gradient_checkpointer as offload
        from simpletuner.helpers.training.gradient_checkpointing_interval import (
            get_checkpoint_backend,
            set_checkpoint_backend,
        )

        class Layer(GradientCheckpointingLayer):
            def __init__(self):
                super().__init__()
                self.attention = torch.nn.Linear(4, 4)
                self.mlp = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.SiLU())

            def forward(self, hidden, *, mask):
                return hidden + self.mlp(self.attention(hidden) * mask)

        class Decoder(PreTrainedModel):
            supports_gradient_checkpointing = True

            def __init__(self):
                super().__init__(PretrainedConfig())
                self.layers = torch.nn.ModuleList([Layer() for _ in range(5)])
                self.gradient_checkpointing = False

            def forward(self, hidden, mask):
                for layer in self.layers[:5]:
                    hidden = layer(hidden, mask=mask)
                return hidden

        self.addCleanup(set_checkpoint_backend, get_checkpoint_backend())
        for backend, interval, stride, swap, checkpoints, replay in (
            ("torch", 2, None, False, 3, [0, 1, 2, 3, 4]),
            ("torch", 2, 4, False, 2, [0, 1, 4]),
            ("unsloth", 2, 4, False, 2, [0, 1, 4]),
            ("unsloth", None, None, False, 5, [0, 1, 2, 3, 4]),
            ("torch", 2, 4, True, 3, [0, 1, 4]),
            ("torch-ffn", 2, None, False, 3, [0, 2, 4]),
            ("unsloth-ffn", 2, 4, False, 3, [0, 1, 4]),
        ):
            with self.subTest(backend=backend, interval=interval, stride=stride, swap=swap):
                component = Qwen4Checkpointing()
                decoder = Decoder().train()
                component.model = SimpleNamespace(language_model=decoder)
                self.model.model = component
                if swap:
                    component._musubi_block_swap = Mock()
                self.model.config.gradient_checkpointing_backend = backend
                self.model.config.gradient_checkpointing_interval = interval
                self.model.config.gradient_checkpointing_segment_stride = stride
                with (
                    patch.object(torch.cuda, "is_available", return_value=True),
                    patch.object(self.model, "unwrap_model", return_value=component),
                ):
                    self.model.apply_gradient_checkpointing_settings()
                keys = list(decoder.state_dict())
                inputs = torch.randn(3, 4)
                mask = torch.rand(3, 1)

                def run():
                    decoder.zero_grad()
                    output = decoder(inputs, mask)
                    output.sum().backward()
                    return output.detach(), [p.grad.clone() for p in decoder.parameters()]

                expected = run()
                attention, mlp = [], []
                for index, layer in enumerate(decoder.layers):
                    layer.attention.register_forward_pre_hook(lambda *_args, i=index: attention.append(i))
                    layer.mlp[0].register_forward_pre_hook(lambda *_args, i=index: mlp.append(i))

                component.enable_gradient_checkpointing()
                with (
                    patch.object(offload, "offloaded_checkpoint", wraps=offload.offloaded_checkpoint) as offloaded,
                    patch.object(torch.utils.checkpoint, "checkpoint", wraps=torch.utils.checkpoint.checkpoint) as standard,
                ):
                    torch.testing.assert_close(run(), expected)
                    self.assertEqual(offloaded.call_count, checkpoints if backend.startswith("unsloth") else 0)
                    self.assertEqual(standard.call_count, checkpoints if backend.startswith("torch") else 0)
                    if offloaded.called:
                        labels = [call.kwargs["offload_label"] for call in offloaded.call_args_list]
                        self.assertEqual(len(set(labels)), checkpoints)
                        scope = "ffn" if backend.endswith("-ffn") else "segment" if interval else "layer"
                        self.assertTrue(all(label.startswith(f"qwen4.{id(component)}.{scope}.") for label in labels))
                        if scope == "segment":
                            self.assertEqual([label.split(".")[-1] for label in labels], ["0", "4"])
                self.assertEqual(sorted(mlp[5:]), replay)
                self.assertEqual(sorted(attention[5:]), [] if backend.endswith("-ffn") else replay)
                self.assertEqual(list(decoder.state_dict()), keys)
                component.disable_gradient_checkpointing()
                torch.testing.assert_close(run(), expected)
                component.enable_gradient_checkpointing()
                torch.testing.assert_close(run(), expected)

    def test_decoder_activation_settings_and_prefetch(self):
        from simpletuner.helpers.configuration.cmd_args import get_argument_parser
        from simpletuner.helpers.models.qwen4.activations import Qwen4Activations
        from simpletuner.helpers.training.gradient_checkpointing_interval import supports_activation_prefetch

        parser = get_argument_parser()
        args = parser.parse_args(
            [
                "--model_family=qwen4",
                "--model_type=lora",
                "--optimizer=torch-adamw",
                "--output_dir=output",
                "--data_backend_config=example.json",
                "--qwen4_gdn_budget_layers=20",
                "--qwen4_gdn_memory_budget=0",
                "--dynamo_backend=inductor",
                "--dynamo_use_regional_compilation",
            ]
        )
        args.gradient_checkpointing = False
        self.assertEqual(Qwen4Activations.from_config(args), Qwen4Activations(budget_layers=20, budget=0.0))
        self.assertFalse(supports_activation_prefetch(args))
        args.gradient_checkpointing = True
        with self.assertRaisesRegex(ValueError, "Disable gradient checkpointing"):
            Qwen4Activations.from_config(args)
        args.qwen4_gdn_budget_layers = 0
        args.gradient_checkpointing_backend = "unsloth"
        self.assertTrue(supports_activation_prefetch(args))
        args.model_family = "flux"
        self.assertFalse(supports_activation_prefetch(args))
        args.model_family = "qwen4"
        args.gradient_checkpointing_backend = "torch"
        args.gradient_checkpointing_interval = 3
        args.gradient_checkpointing_segment_stride = 8
        args.qwen4_offload_intermediate_layers = 36
        self.assertTrue(supports_activation_prefetch(args))
        self.assertEqual(Qwen4Activations.from_config(args).offload_layers, 36)
        args.gradient_checkpointing_segment_stride = None
        with self.assertRaisesRegex(ValueError, "gap"):
            Qwen4Activations.from_config(args)
        args.qwen4_keep_indexed_layers = 4
        with self.assertRaisesRegex(ValueError, "per-layer"):
            Qwen4Activations.from_config(args)

    def test_decoder_activation_policy_rejects_incompatible_modes(self):
        from simpletuner.helpers.models.qwen4.activations import Qwen4Activations

        regional = dict(dynamo_backend="inductor", dynamo_use_regional_compilation=True)
        for options, message in (
            ({"qwen4_gdn_memory_budget": 1.1}, "between 0 and 1"),
            ({"qwen4_keep_indexed_layers": -1}, "non-negative"),
            ({"qwen4_keep_indexed_layers": 1}, "per-layer"),
            ({"qwen4_gdn_budget_layers": 2, "dynamo_backend": "eager"}, "regional Inductor"),
            ({"qwen4_offload_intermediate_layers": 4, "dynamo_use_regional_compilation": False}, "regional Inductor"),
            ({"qwen4_offload_intermediate_layers": 4, "musubi_blocks_to_swap": 1}, "resident"),
            ({"qwen4_offload_intermediate_layers": 4, "gradient_checkpointing_backend": "torch-ffn"}, "whole-layer"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, message):
                Qwen4Activations.from_config(SimpleNamespace(**(regional | options)))

    def test_decoder_activation_selection_uses_layer_types(self):
        from simpletuner.helpers.models.qwen4.activations import Qwen4Activations
        from simpletuner.helpers.models.qwen4.checkpointing import Qwen4Checkpointing

        layers = [
            SimpleNamespace(
                layer_type="indexed_attention" if i % 4 == 3 else "linear_attention",
                ple=object() if i == 1 else None,
            )
            for i in range(40)
        ]
        component = Qwen4Checkpointing()
        component.model = SimpleNamespace(language_model=SimpleNamespace(layers=layers))
        component.activations = Qwen4Activations(keep_indexed=4)
        component.enable_gradient_checkpointing()
        self.assertEqual([i for i, layer in enumerate(layers, 1) if not layer.gradient_checkpointing], [28, 32, 36, 40])
        budgeted = Qwen4Activations(budget_layers=20).budget_indices(layers)
        self.assertEqual(len(budgeted), 20)
        self.assertEqual(min(budgeted), 2)
        self.assertTrue(all(layers[i].layer_type == "linear_attention" for i in budgeted))
        with self.assertRaisesRegex(ValueError, "28 eligible"):
            Qwen4Activations(budget_layers=29).budget_indices(layers)
        with self.assertRaisesRegex(ValueError, "10 indexed"):
            Qwen4Activations(keep_indexed=11).retained_indices(layers)
        with self.assertRaisesRegex(ValueError, "40 decoder"):
            Qwen4Activations(offload_layers=41).budget_indices(layers)

    def test_intermediate_offload_never_replaces_checkpoint_hooks(self):
        from transformers.modeling_layers import GradientCheckpointingLayer

        from simpletuner.helpers.models.qwen4 import checkpointing
        from simpletuner.helpers.models.qwen4.activations import Qwen4Activations

        class Layer(GradientCheckpointingLayer):
            layer_type = "linear_attention"
            ple = None

            def forward(self, hidden):
                return hidden.sin()

        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Layer() for _ in range(8)])
                self.gradient_checkpointing = False
                self.config = SimpleNamespace()

            def forward(self, hidden):
                for layer in self.layers:
                    hidden = layer(hidden)
                return hidden

        for compile_first in (True, False):
            with self.subTest(compile_first=compile_first):
                component = checkpointing.Qwen4Checkpointing()
                decoder = Decoder()
                component.model = SimpleNamespace(language_model=decoder)
                component.set_gradient_checkpointing_interval(2)
                component.set_gradient_checkpointing_segment_stride(4)
                component.activations = Qwen4Activations(offload_layers=7, checkpointing=True)
                x = torch.randn(4, requires_grad=True)
                expected = decoder(x)
                seen = []

                def offload(layer, forward, config, label, hidden):
                    seen.append(list(decoder.layers).index(layer))
                    return forward(hidden)

                with patch.object(checkpointing, "offload_intermediates", offload):
                    if not compile_first:
                        component.enable_gradient_checkpointing()
                    component.compile_repeated_blocks(backend="eager", fullgraph=True)
                    if compile_first:
                        component.enable_gradient_checkpointing()
                    actual = decoder(x)
                    torch.testing.assert_close(actual, expected)
                    torch.testing.assert_close(torch.autograd.grad(actual.sum(), x), torch.autograd.grad(expected.sum(), x))
                self.assertEqual(seen, [2, 3, 6])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for intermediate offload")
    def test_offload_only_independent_moe_rows_and_gdn_states(self):
        from simpletuner.helpers.models.qwen4.activations import offload_intermediates
        from simpletuner.helpers.training import offloaded_gradient_checkpointer as offload

        config = SimpleNamespace(
            num_experts_per_tok=2, hidden_size=8, linear_num_value_heads=2, linear_key_head_dim=4, linear_value_head_dim=4
        )
        layer = torch.nn.Linear(8, 130, bias=False, dtype=torch.bfloat16, device="cuda")
        layer.register_buffer("state", torch.zeros(1, 2, 2, 4, 4, device="cuda"))
        hidden = torch.randn(1, 65, 8, requires_grad=True, device="cuda")
        rows = torch.randn_like(layer.weight)
        states = torch.randn_like(layer.state)
        view = torch.zeros(131, 8, device="cuda", dtype=torch.bfloat16)[1:]
        saved = []

        class Save(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(rows, states, layer.weight.detach(), layer.state, view)
                return x.square()

            @staticmethod
            def backward(ctx, grad):
                saved.extend(ctx.saved_tensors)
                return 2 * grad * hidden

        with (
            patch.object(offload, "_PINNED_MEMORY_POOL", offload._PinnedMemoryPool()),
            patch.object(offload, "_ACTIVATION_PREFETCH_ENABLED", False),
            patch.object(offload.CPUOffloadHooks, "pack", autospec=True, side_effect=offload.CPUOffloadHooks.pack) as pack,
        ):
            output = offload_intermediates(layer, Save.apply, config, "test", hidden)
            output.sum().backward()
            self.assertEqual(pack.call_count, 2)
        torch.testing.assert_close(hidden.grad, 2 * hidden)
        torch.testing.assert_close(saved, [rows, states, layer.weight, layer.state, view])

    @unittest.skipUnless(hasattr(torch.autograd.graph, "region_activation_memory_budget"), "Requires regional budgets")
    def test_regional_budget_is_local_to_selected_graphs(self):
        from transformers.modeling_layers import GradientCheckpointingLayer

        from simpletuner.helpers.models.qwen4.activations import Qwen4Activations
        from simpletuner.helpers.models.qwen4.checkpointing import compile_decoder_layers

        class Layer(GradientCheckpointingLayer):
            layer_type = "linear_attention"
            ple = None

            def forward(self, x):
                return x.sin().square()

        graphs = []

        def backend(graph, inputs):
            graphs.append(graph)
            return graph

        layers = [Layer() for _ in range(4)]
        plan = Qwen4Activations(budget_layers=2, budget=0.45)
        compile_decoder_layers(layers, backend=backend, fullgraph=True, activations=plan)
        x = torch.randn(8, 4, requires_grad=True)
        y = sum(layer(x) for layer in layers)
        torch.testing.assert_close(y, 4 * x.sin().square())
        torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], 8 * x.sin() * x.cos())
        self.assertEqual(len(graphs), 2)
        for graph, expected in zip(graphs, (0.45, None), strict=True):
            budgets = {
                node.meta.get("custom", {}).get("_region_activation_memory_budget")
                for node in graph.graph.nodes
                if node.op == "call_method"
            }
            self.assertEqual(budgets, {expected})

    def test_decoder_regions_share_graph_and_replay_dropout_outside_compile(self):
        import logging
        from functools import partial

        from torch.utils.checkpoint import checkpoint
        from transformers.modeling_layers import GradientCheckpointingLayer

        from simpletuner.helpers.models.qwen4.checkpointing import compile_decoder_layers
        from simpletuner.helpers.musubi_block_swap import MusubiBlockSwapManager

        class Decoder(GradientCheckpointingLayer):
            layer_type = "linear_attention"
            ple = None

            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(8, 8)
                self.dropout = torch.nn.Dropout(0.2)

            def forward(self, inputs, *, mask):
                return self.proj(self.dropout(inputs)) * mask

        graphs = []

        def backend(graph, inputs):
            graphs.append(graph)
            return graph.forward

        self.assertTrue(self.model.REGIONAL_COMPILE_REPEATED_BLOCKS)
        layers = torch.nn.ModuleList([Decoder(), Decoder()])
        keys = list(layers.state_dict())
        inputs = torch.randn(4, 8)
        mask = torch.rand(4, 1)

        def run():
            torch.manual_seed(42)
            layers.zero_grad()
            x = inputs.clone().requires_grad_()
            for layer in layers:
                x = layer(x, mask=mask)
            x.sum().backward()
            return x.detach(), [p.grad.clone() for p in layers.parameters()]

        expected = run()
        compile_decoder_layers(layers, backend=backend, fullgraph=True)
        calls = Mock(wraps=partial(checkpoint, use_reentrant=False))
        swap = MusubiBlockSwapManager([1], torch.device("cpu"), logging.getLogger(__name__))
        swap.compiled_blocks = True
        swap._ensure_lifecycle_hooks(layers, torch.device("cpu"), grad_enabled=True)
        for layer in layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = calls
        with patch.object(swap, "stream_in", wraps=swap.stream_in) as stream_in:
            torch.testing.assert_close(run(), expected)
            self.assertEqual(stream_in.call_count, 2)
        self.assertEqual(calls.call_count, 2)
        self.assertEqual(len(graphs), 1)
        self.assertNotIn("tag_activation_checkpoint", graphs[0].code)
        for layer in layers:
            layer.gradient_checkpointing = False
        torch.testing.assert_close(run(), expected)
        self.assertEqual(calls.call_count, 2)
        self.assertEqual(list(layers.state_dict()), keys)

    def test_compile_budget_is_shared_within_each_decoder_kind(self):
        from transformers.modeling_layers import GradientCheckpointingLayer

        from simpletuner.helpers.models.qwen4.checkpointing import compile_decoder_layers

        class Decoder(GradientCheckpointingLayer):
            def __init__(self, kind, ple=None):
                super().__init__()
                self.layer_type = kind
                self.ple = ple

            def forward(self, inputs):
                if self.ple is not None:
                    inputs = self.ple(inputs)
                return inputs.sin() if self.layer_type == "linear_attention" else inputs.cos()

        layers = [
            Decoder("linear_attention", torch.nn.SiLU()),
            Decoder("indexed_attention"),
            Decoder("linear_attention"),
            Decoder("indexed_attention"),
        ]
        calls = []

        def backend(graph, inputs):
            def run(*args):
                calls.append(graph)
                return graph(*args)

            return run

        compile_decoder_layers(layers, backend=backend, dynamic=False, fullgraph=True, recompile_limit=3)
        for length in (8, 12, 16, 8):
            x = torch.randn(length, 4, requires_grad=True)
            outputs = [layer(x) for layer in layers]
            expected = [torch.nn.functional.silu(x).sin(), x.cos(), x.sin(), x.cos()]
            torch.testing.assert_close(outputs, expected)
            torch.testing.assert_close(
                torch.autograd.grad(sum(outputs).sum(), x), torch.autograd.grad(sum(expected).sum(), x)
            )
        self.assertEqual(len(calls), 16)
        self.assertEqual(len(set(calls)), 9)

    def test_cpp_decoder_replays_the_same_dropout_mask(self):
        from functools import partial

        from torch.utils.checkpoint import checkpoint
        from transformers.modeling_layers import GradientCheckpointingLayer

        from simpletuner.helpers.models.qwen4.checkpointing import compile_decoder_layers

        class Decoder(GradientCheckpointingLayer):
            layer_type = "linear_attention"
            ple = None

            def forward(self, inputs):
                return torch.nn.functional.dropout(inputs, p=0.5).square()

        layer = Decoder()
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
        compile_decoder_layers([layer], backend="inductor", fullgraph=True, options={"cpp_wrapper": True})
        inputs = torch.ones(128, requires_grad=True)
        output = layer(inputs)
        output.sum().backward()
        self.assertTrue(output.any())
        torch.testing.assert_close(inputs.grad, 2 * output)

    def test_int8_expert_storage_and_gradients(self):
        from simpletuner.helpers.training.quantisation import pipeline_quantization_presets

        class Experts(torch.nn.Module):
            def forward(self, x, name):
                return x @ getattr(self, name).transpose(1, 2)

        self.assertNotIn("int8-sdnq", pipeline_quantization_presets("flux"))
        for precision in ("int8-quanto", "int8-torchao", "int8-sdnq"):
            with self.subTest(precision=precision):
                self.assertIn(precision, pipeline_quantization_presets("qwen4"))
                self.model.config.base_model_precision = precision
                self.model.config.quantize_via = "cpu"
                self.model.check_user_config()
                experts = Experts()
                weights = {"gate_up_proj": torch.randn(4, 256, 64), "down_proj": torch.randn(4, 64, 128)}
                for name, value in weights.items():
                    experts.register_parameter(name, torch.nn.Parameter(value.clone(), requires_grad=False))
                layer = torch.nn.Module()
                layer.mlp = torch.nn.Module()
                layer.mlp.experts = experts
                qwen.quantize_experts([layer], self.model.config)
                for name, value in weights.items():
                    self.assertFalse(hasattr(experts, name))
                    packed = layer.mlp.experts.weights[name]
                    self.assertFalse(packed.requires_grad)
                    self.assertEqual(packed.shape, value.flatten(0, 1).shape)
                    restored = packed.dequantize().view_as(value)
                    self.assertLess((restored - value).norm() / value.norm(), 0.03)
                    x = torch.randn(4, 1, value.size(-1), requires_grad=True)
                    layer.mlp.experts(x, name).sum().backward()
                    self.assertFalse(hasattr(experts, name))
                    torch.testing.assert_close(x.grad.squeeze(1), restored.sum(1), atol=1e-4, rtol=1e-4)

    def test_ddp_excludes_only_frozen_ngram_tables_from_initial_sync(self):
        base = self._multimodal_model()
        self.model.model = base
        for layer in base.model.language_model.layers:
            layer.ple = torch.nn.Module()
            layer.ple.ple_embedding = torch.nn.Module()
            layer.ple.ple_embedding.ngram_embedding = torch.nn.Embedding(16, 8)
        base.model.language_model.layers[0].ple.requires_grad_(False)
        base._ddp_params_and_buffers_to_ignore = {"model.visual.weight"}
        self.model.before_accelerator_prepare()
        self.assertEqual(
            base._ddp_params_and_buffers_to_ignore,
            {"model.visual.weight", "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight"},
        )

    def test_ngram_table_stays_on_host_during_block_moves(self):
        table = torch.nn.Embedding(16, 8)
        lookup = torch.nn.Module()
        lookup.ngram_embedding = table
        qwen.offload_ngram_tables([SimpleNamespace(ple=None), SimpleNamespace(ple=SimpleNamespace(ple_embedding=lookup))])
        lookup.to("meta")
        indices = torch.tensor([[3, 4, 3]])
        self.assertEqual(lookup.ngram_embedding.weight.device.type, "cpu")
        self.assertFalse(lookup.ngram_embedding.weight.requires_grad)
        torch.testing.assert_close(lookup.ngram_embedding(indices), table(indices))

    @staticmethod
    def _multimodal_model():
        base = torch.nn.Module()
        base.lm_head = torch.nn.Linear(64, 32)
        base.model = torch.nn.Module()
        base.model.visual = torch.nn.Linear(64, 32)
        text = base.model.language_model = torch.nn.Module()
        text.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
        text.layers[0].self_attn = torch.nn.Module()
        text.layers[0].self_attn.q_proj = torch.nn.Linear(64, 32, bias=False)
        return base.requires_grad_(False)

    def test_musubi_moves_nested_blocks_individually(self):
        from simpletuner.helpers.training.trainer import Trainer

        base = self._multimodal_model()
        base.musubi_block_container = "model.language_model"
        manager = base._musubi_block_swap = Mock(block_indices={1})
        trainer = object.__new__(Trainer)
        trainer.config = SimpleNamespace(musubi_blocks_to_swap=1)
        trainer.accelerator = self.model.accelerator
        trainer._move_model_with_block_swap(base)
        device = trainer.accelerator.device
        manager.move_module.assert_any_call(base.lm_head, device)
        manager.move_module.assert_any_call(base.model.visual, device)
        first, second = base.model.language_model.layers
        manager.stream_in.assert_called_once_with(first, device)
        manager.stream_out.assert_called_once_with(second)

    def test_ramtorch_learns_decoder_execution_order(self):
        from simpletuner.helpers.ramtorch.modules.linear import CPUBouncingLinear
        from simpletuner.helpers.training.state_tracker import StateTracker

        class Decoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(3)])
                self.output = torch.nn.Linear(4, 4)

            def forward(self, x):
                return self.output(self.layers[1](self.layers[2](self.layers[0](x))))

        self.model.config.ramtorch = True
        base = self.model.model = self._multimodal_model()
        decoder = base.model.language_model = Decoder().requires_grad_(False)
        StateTracker.reset_ramtorch_prefetch_orders()
        self.addCleanup(StateTracker.reset_ramtorch_prefetch_orders)
        with patch.dict("os.environ", SIMPLETUNER_RAMTORCH_PREFETCH_LEARNED_MIN_OBSERVATIONS="2"):
            self.assertEqual(self.model.apply_ramtorch_to_transformer(), 3)
            self.assertNotIsInstance(decoder.output, CPUBouncingLinear)
            for _ in range(3):
                decoder(torch.ones(1, 4))
        self.assertEqual(StateTracker.get_ramtorch_prefetch_successor("model.language_model.layers", "layers.0"), "layers.2")

    def test_ramtorch_offloads_only_language_projections_and_trains_lokr(self):
        from simpletuner.helpers.ramtorch.modules.linear import CPUBouncingLinear

        base = self.model.model = self._multimodal_model()
        self.model.config.ramtorch = True
        self.model.config.ramtorch_disable_sync_hooks = True
        (preset,) = self.model.get_acceleration_presets()
        self.assertEqual(self.model.max_swappable_blocks(), 39)
        self.model.config.ramtorch_target_modules = [preset.config["ramtorch_target_modules"]]
        self.assertEqual(self.model.apply_ramtorch_to_transformer(), 1)
        projection = base.model.language_model.layers[0].self_attn.q_proj
        self.assertIsInstance(projection, CPUBouncingLinear)
        self.assertNotIsInstance(base.lm_head, CPUBouncingLinear)
        self.assertNotIsInstance(base.model.visual, CPUBouncingLinear)
        trainer = self._lokr_trainer(base, {"algo": "lokr", "linear_dim": 2, "linear_alpha": 2, "factor": 4})
        trainer.init_trainable_peft_adapter()
        (adapter,) = trainer.lycoris_wrapped_network.loras
        self.assertTrue(adapter.bypass_mode)
        projection(torch.randn(4, 64)).square().sum().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in adapter.parameters()))
        self.assertIsNone(projection.weight.grad)

    def test_lycoris_requires_lokr(self):
        self.model.config.lora_type = "lycoris"
        with self.assertRaisesRegex(ValueError, "configuration file"):
            self.model.check_user_config()
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "lycoris_config.json"
        self.model.config.lycoris_config = str(path)
        for config in (
            {"algo": "loha"},
            {"algo": "lokr", "apply_preset": {"module_algo_map": {"Attention": {"algo": "loha"}}}},
        ):
            path.write_text(json.dumps(config))
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "LoKr|lokr"):
                self.model.check_user_config()

    def _lokr_trainer(self, base, config):
        from simpletuner.helpers.training.trainer import Trainer

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model.get_trained_component = Mock(return_value=base)
        trainer = object.__new__(Trainer)
        trainer.config = self.model.config
        trainer.model = self.model
        trainer.accelerator = Mock()
        trainer._send_webhook_msg = Mock()
        trainer._tlora_active = False
        trainer._tlora_config = None
        trainer.config.init_lora = trainer.config.init_lokr_norm = None
        trainer.config.lora_type = "lycoris"
        trainer.config.lycoris_config = str(root / "lycoris_config.json")
        Path(trainer.config.lycoris_config).write_text(json.dumps(config))
        self.model.check_user_config()
        return trainer

    def test_lokr_rejects_unmatched_targets(self):
        from lycoris import LycorisNetwork

        previous = LycorisNetwork.TARGET_REPLACE_NAME
        config = {"algo": "lokr", "apply_preset": {"target_name": ["no_such_layer"]}}
        trainer = self._lokr_trainer(torch.nn.Sequential(torch.nn.Linear(16, 16)), config)
        with self.assertRaisesRegex(ValueError, "No LyCORIS modules matched"):
            trainer.init_trainable_peft_adapter()
        self.assertIs(LycorisNetwork.TARGET_REPLACE_NAME, previous)

    def test_lokr_training_estimate_and_reload(self):
        from lycoris import LycorisNetwork, create_lycoris_from_weights

        from simpletuner.helpers.models.qwen4.disk_use_estimator import DiskUseEstimator

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        settings = {"algo": "lokr", "multiplier": 0.5, "linear_dim": 2, "linear_alpha": 2, "factor": 4}
        shared = Path(__file__).parents[1] / "simpletuner/examples/_shared/lycoris_config.json"
        paths = (
            "model.language_model.layers.0.linear_attn.in_proj_qkv",
            "model.language_model.layers.0.linear_attn.out_proj",
            "model.language_model.layers.1.self_attn.q_proj",
            "model.language_model.layers.1.mlp.shared_expert.up_proj",
            "model.language_model.layers.1.self_attn.indexer.q_proj",
            "model.visual.layers.0.self_attn.q_proj",
            "lm_head",
        )
        for config, expected in ((settings, 3), (json.loads(shared.read_text()), 4)):
            with self.subTest(config=config):
                base = torch.nn.Module()
                for path in paths:
                    *parents, name = path.split(".")
                    module = base
                    for parent in parents:
                        if not hasattr(module, parent):
                            module.add_module(parent, torch.nn.Module())
                        module = module.get_submodule(parent)
                    module.add_module(name, torch.nn.Linear(64, 32, bias=False))
                base.requires_grad_(False)
                inputs = torch.randn(2, 64)

                def predict():
                    return torch.stack([base.get_submodule(key)(inputs) for key in paths])

                original = predict()
                trainer = self._lokr_trainer(base, config)
                previous = LycorisNetwork.TARGET_REPLACE_NAME
                trainer.init_trainable_peft_adapter()
                self.assertIs(LycorisNetwork.TARGET_REPLACE_NAME, previous)
                self.assertEqual(trainer.lycoris_config, config)
                network = trainer.lycoris_wrapped_network
                self.assertEqual(len(network.loras), expected)
                estimator = DiskUseEstimator({"model_type": "lora", "lora_type": "lycoris", "lycoris_config": config})
                shapes = [(key, value.shape) for key, value in base.named_parameters()]
                self.assertEqual(
                    estimator.trainable_parameters(qwen.Qwen4, shapes), sum(p.numel() for p in network.parameters())
                )
                optimizer = torch.optim.SGD(network.parameters(), lr=0.01)
                predict().sum().backward()
                optimizer.step()
                trained = predict().detach()
                for index in range(len(paths)):
                    self.assertEqual(torch.equal(trained[index], original[index]), index >= expected)
                filename = str(root / "pytorch_lora_weights.safetensors")
                network.save_weights(filename, dtype=torch.float32, metadata={})
                network.restore()
                torch.testing.assert_close(predict(), original)
                loaded, _ = create_lycoris_from_weights(config["multiplier"], filename, base)
                loaded.apply_to()
                loaded.eval()
                torch.testing.assert_close(predict(), trained)
                loaded.restore()
                loaded.merge_to(config["multiplier"])
                torch.testing.assert_close(predict(), trained)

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

    def test_shifted_loss_keeps_gradients_for_trainable_head(self):
        hidden = torch.randn(2, 9, 8, requires_grad=True)
        weight = torch.randn(17, 8, requires_grad=True)
        labels = torch.randint(0, 17, (2, 9))
        labels[:, 3:6] = -100
        expected = torch.nn.functional.cross_entropy((hidden[:, :-1] @ weight.T).flatten(0, 1), labels[:, 1:].flatten())
        loss = qwen.next_token_loss(hidden, weight, labels)
        params = (hidden, weight)
        torch.testing.assert_close(torch.autograd.grad(loss, params), torch.autograd.grad(expected, params))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Requires CUDA BF16")
    def test_frozen_bf16_loss_matches_float32_softmax_on_masked_chunks(self):
        torch.manual_seed(42)
        device = "cuda"
        weight = torch.randn(16513, 128, dtype=torch.bfloat16, device=device) * 0.2
        hidden = torch.randn(2, 665, 128, device=device, requires_grad=True)
        labels = torch.randint(0, len(weight), hidden.shape[:2], device=device)
        labels[0, :300] = -100
        labels[1, -4:] = -100
        labels[0, -1] = len(weight) - 1
        logits = hidden[:, :-1].bfloat16().float() @ weight.float().T
        expected = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels[:, 1:].flatten())
        with torch.autocast(device, dtype=torch.bfloat16):
            loss = qwen.next_token_loss(hidden, weight, labels)
        torch.testing.assert_close(loss, expected)
        actual_grad = torch.autograd.grad(loss * 0.5, hidden)[0]
        expected_grad = torch.autograd.grad(expected * 0.5, hidden)[0]
        self.assertLess((actual_grad - expected_grad).norm() / expected_grad.norm(), 0.005)
        self.assertEqual(actual_grad[0, :299].count_nonzero(), 0)
        self.assertEqual(actual_grad[:, -1].count_nonzero(), 0)

    def test_shifted_loss_matches_bf16_head_with_fp32_hidden_states(self):
        device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
        hidden = torch.randn(2, 5, 4, device=device, requires_grad=True)
        weight = torch.randn(19, 4, device=device, dtype=torch.bfloat16)
        labels = torch.tensor([[-100, -100, 2, 3, -100], [1, 2, 3, 4, 5]], device=device)
        with torch.autocast(device, dtype=torch.bfloat16):
            expected = qwen.next_token_loss(hidden.bfloat16(), weight, labels)
            loss = qwen.next_token_loss(hidden, weight, labels)
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(torch.autograd.grad(loss, hidden)[0], torch.autograd.grad(expected, hidden)[0])

    def test_later_media_and_completion_only_keep_different_label_spans(self):
        encoder = Mock()
        encoder.render_tokens_and_labels.return_value = (
            [1, 2, 1, 3, 1, 4, 1, 5],
            [-100, -100, -100, 3, -100, -100, -100, 5],
        )
        processor = Mock()
        processor.tokenizer.tokenize_segment.return_value = [1]
        processor.return_value = {"input_ids": torch.tensor([[1, 2, 1, 3, 1, 4, 4, 4, 1, 5]])}
        record = {
            "messages": [
                {"role": "user", "content": "Ask"},
                {"role": "assistant", "content": "A"},
                {"role": "user", "content": [{"type": "image"}]},
                {"role": "assistant", "content": "B"},
            ],
            "images": ["photo"],
        }

        def labels():
            return qwen.encode_record(record, encoder, processor, 10)["labels"][0].tolist()

        self.assertEqual(labels(), [-100, -100, -100, 3, -100, -100, -100, -100, -100, 5])
        record["completion_turns"] = 1
        self.assertEqual(labels(), [-100] * 9 + [5])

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
