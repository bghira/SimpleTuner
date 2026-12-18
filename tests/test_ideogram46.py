import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from peft import get_peft_model_state_dict
from PIL import Image
from safetensors.torch import load_file, save_file
from torch import nn

from simpletuner.helpers.models.all import get_model_flavour_choices
from simpletuner.helpers.models.common import ImageModelFoundation, PipelineTypes
from simpletuner.helpers.models.ideogram.constants import (
    IDEOGRAM_40_REPOS,
    IDEOGRAM_46_REPOS,
    IMAGE_POSITION_OFFSET,
    INPUT_IMAGE_LATENT_INDICATOR,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
    SEQUENCE_PADDING_INDICATOR,
)
from simpletuner.helpers.models.ideogram.latent_norm import get_latent_norm
from simpletuner.helpers.models.ideogram.model import Ideogram4
from simpletuner.helpers.models.ideogram.pipeline import (
    Ideogram4Pipeline,
    Ideogram4PipelineConfig,
    _build_transformer,
    _tokenize_prompt,
)
from simpletuner.helpers.models.ideogram.quantized_loading import Fp8Linear, quantize_weight_to_fp8, swap_linears_to_bnb4bit
from simpletuner.helpers.models.ideogram.reference import normalize_v46_latents, pack_reference_batch, patchify_latents
from simpletuner.helpers.models.ideogram.text_projection import Ideogram4TextProjection
from simpletuner.helpers.models.ideogram.transformer import Ideogram4Config, Ideogram4Transformer
from simpletuner.simpletuner_sdk.server.services.models_service import ModelsService

CPU = torch.device("cpu")


def _config():
    return Ideogram4Config(
        emb_dim=24,
        num_heads=1,
        num_layers=1,
        intermediate_size=48,
        adanln_dim=8,
        llm_features_dim=16,
        mrope_section=(4, 4, 4),
        ref_in_channels=512,
    )


def _model(flavour="4.6", **config):
    model = Ideogram4.__new__(Ideogram4)
    defaults = {
        "model_flavour": flavour,
        "model_family": "ideogram",
        "lora_format": "comfyui",
        "pretrained_model_name_or_path": None,
        "pretrained_vae_model_name_or_path": None,
        "vae_path": None,
        "controlnet": False,
        "control": False,
        "weight_dtype": torch.float32,
    }
    model.config = SimpleNamespace(**(defaults | config))
    model.accelerator = SimpleNamespace(device=CPU)
    model.setup_model_flavour()
    return model


class Ideogram46Tests(unittest.TestCase):
    def test_training_assistant_defaults_only_for_standard_46_lora(self):
        for config, expected in (
            *[({"flavour": flavour}, True) for flavour in IDEOGRAM_46_REPOS],
            ({"flavour": None}, True),
            ({"flavour": None, "pretrained_model_name_or_path": IDEOGRAM_40_REPOS["fp8"]}, False),
            ({"flavour": "fp8"}, False),
            ({"flavour": "nf4", "assistant_lora_path": Ideogram4.ASSISTANT_LORA_PATH}, False),
            ({"disable_assistant_lora": True}, False),
            ({"model_type": "full"}, False),
            ({"lora_type": "lycoris"}, False),
            ({"assistant_lora_path": "custom/adapter"}, True),
            ({"assistant_lora_path": "custom/adapter", "assistant_lora_weight_name": "custom.safetensors"}, True),
        ):
            with self.subTest(config=config):
                model = _model(**({"model_type": "lora"} | config))
                model.model = object()
                model.assistant_adapter_name = "assistant"
                model.assistant_lora_loaded = False
                model.unwrap_model = lambda **kwargs: model.model
                with (
                    mock.patch.object(ImageModelFoundation, "check_user_config"),
                    mock.patch.object(ImageModelFoundation, "add_lora_adapter"),
                    mock.patch.object(model, "apply_model_specific_freeze"),
                    mock.patch(
                        "simpletuner.helpers.models.ideogram.model.load_assistant_adapter",
                        return_value=True,
                    ) as load,
                ):
                    model.check_user_config()
                    model.add_lora_adapter()
                self.assertEqual(load.called, expected)
                self.assertEqual(model.assistant_lora_loaded, expected)
                if expected:
                    self.assertEqual(
                        load.call_args.kwargs["lora_path"], config.get("assistant_lora_path", Ideogram4.ASSISTANT_LORA_PATH)
                    )
                    default_weight = None if "assistant_lora_path" in config else Ideogram4.ASSISTANT_LORA_WEIGHT_NAME
                    self.assertEqual(
                        load.call_args.kwargs["weight_name"], config.get("assistant_lora_weight_name", default_weight)
                    )
                else:
                    self.assertIsNone(getattr(model.config, "assistant_lora_weight_name", None))

    def test_comfyui_training_assistant_is_frozen_and_disabled_for_validation(self):
        layer = "layers.0.attention.qkv"
        config = _config()
        torch.manual_seed(17)
        weights = {
            f"diffusion_model.{layer}.lora_A.weight": torch.randn(2, 24) * 0.1,
            f"diffusion_model.{layer}.lora_B.weight": torch.randn(72, 2) * 0.1,
        }
        inputs = {
            "llm_features": torch.randn(1, 3, 16),
            "x": torch.randn(1, 3, 128),
            "t": torch.tensor([0.5]),
            "position_ids": torch.arange(3).reshape(1, 3, 1).expand(-1, -1, 3),
            "segment_ids": torch.ones(1, 3, dtype=torch.long),
            "indicator": torch.tensor([[LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR, OUTPUT_IMAGE_INDICATOR]]),
        }
        for flavour in ("4.6", "4.6-fp8"):
            with self.subTest(flavour=flavour), tempfile.TemporaryDirectory() as directory:
                filename = str(Path(directory, "assistant.safetensors"))
                save_file(weights, filename)
                model = _model(
                    flavour,
                    model_type="lora",
                    lora_type="standard",
                    lora_rank=2,
                    lora_alpha=2,
                    lora_dropout=0.0,
                    lora_initialisation_style=True,
                    assistant_lora_path=filename,
                )
                model.accelerator.unwrap_model = lambda transformer, **kwargs: transformer
                model.assistant_adapter_name = "assistant"
                base = Ideogram4Transformer(config).state_dict()
                if flavour == "4.6-fp8":
                    weight, scale = quantize_weight_to_fp8(base[f"{layer}.weight"])
                    base[f"{layer}.weight"], base[f"{layer}.weight_scale"] = weight, scale
                model.model = _build_transformer(config, base, CPU, torch.bfloat16)
                clean = model.model(**inputs).detach()
                with mock.patch.object(ImageModelFoundation, "check_user_config"):
                    model.check_user_config()
                model.add_lora_adapter()
                self.assertTrue(model.assistant_lora_loaded)
                model.configure_assistant_lora_for_training()
                adapted = model.model(**inputs)
                self.assertFalse(torch.equal(adapted, clean))
                adapted.square().mean().backward()
                assistant = [param for name, param in model.model.named_parameters() if ".assistant." in name]
                self.assertTrue(assistant)
                self.assertTrue(all(not param.requires_grad and param.grad is None for param in assistant))
                self.assertTrue(model.model.layers[0].attention.qkv.lora_B["default"].weight.grad is not None)
                saved = get_peft_model_state_dict(model.model)
                self.assertTrue(all("assistant" not in key for key in saved))
                model.configure_assistant_lora_for_inference()
                torch.testing.assert_close(model.model(**inputs), clean)

    def test_no_flavour_uses_bf16_and_a_known_legacy_repo_still_uses_40(self):
        model = _model(None)
        repository = IDEOGRAM_46_REPOS["4.6"]
        self.assertEqual(model.config.model_flavour, "4.6")
        self.assertEqual(model._base_repo_id(), repository)
        self.assertEqual(model._repo_id(), repository)
        pipeline_config = Ideogram4PipelineConfig()
        self.assertEqual(pipeline_config.weights_repo, repository)
        self.assertTrue(pipeline_config.is_v46)

        for flavour, repository in IDEOGRAM_40_REPOS.items():
            with self.subTest(flavour=flavour):
                model = _model(None, pretrained_model_name_or_path=repository)
                self.assertEqual(model.config.model_flavour, flavour)
                self.assertEqual(model._repo_id(), repository)
                self.assertTrue(model.uses_validation_negative_prompt())
                self.assertFalse(model.supports_conditioning_dataset())

    def test_registry_defaults_to_46_and_advertises_optional_references(self):
        flavours = get_model_flavour_choices("ideogram")
        self.assertEqual(flavours, [*IDEOGRAM_46_REPOS, *IDEOGRAM_40_REPOS])
        service = ModelsService()
        self.assertEqual(service.get_model_details("ideogram")["default_flavour"], "4.6")
        for flavour in [None, *flavours]:
            with self.subTest(flavour=flavour):
                capabilities = service.evaluate_requirements("ideogram", {"model_flavour": flavour})
                supports_references = flavour is None or flavour in IDEOGRAM_46_REPOS
                self.assertEqual(capabilities["supports_conditioning_dataset"], supports_references)
                self.assertEqual(capabilities["requires_conditioning_latents"], supports_references)
                self.assertFalse(capabilities["requires_conditioning_dataset"])

    def test_flavours_and_comfyui_export_share_the_native_fused_paths(self):
        qkv = "layers.0.attention.qkv"
        ref = "ref_latent_proj"
        weights = {
            f"{module}.lora_{part}.weight": torch.randn(shape)
            for module, out, size in ((qkv, 72, 24), (ref, 24, 512))
            for part, shape in (("A", (2, size)), ("B", (out, 2)))
        }
        for flavour, repository in IDEOGRAM_46_REPOS.items():
            with self.subTest(flavour=flavour), tempfile.TemporaryDirectory() as directory:
                model = _model(flavour)
                self.assertEqual(model.config.pretrained_model_name_or_path, repository)
                self.assertTrue(model.supports_conditioning_dataset())
                self.assertTrue(model.requires_conditioning_latents())
                self.assertFalse(model.uses_validation_negative_prompt())
                self.assertIs(model.PIPELINE_CLASSES[PipelineTypes.IMG2IMG], Ideogram4Pipeline)
                model.save_lora_weights(
                    directory,
                    weight_name="adapter.safetensors",
                    transformer_lora_layers=weights,
                    transformer_lora_adapter_metadata={"lora_alpha": 6},
                )
                saved = load_file(Path(directory, "adapter.safetensors"))
                self.assertEqual(
                    set(saved),
                    {f"diffusion_model.{key}" for key in (*weights, f"{qkv}.alpha", f"{ref}.alpha")},
                )
                converted, alphas = model._convert_lora_state_dict_from_comfyui(saved, target_prefix="transformer")
                self.assertEqual(
                    alphas,
                    {f"transformer.{qkv}.alpha": 6.0, f"transformer.{ref}.alpha": 6.0},
                )
                for key, value in weights.items():
                    restored = key.replace(".lora_A.", ".lora.down.").replace(".lora_B.", ".lora.up.")
                    torch.testing.assert_close(converted[f"transformer.{restored}"], value)
        legacy = _model("fp8")
        self.assertFalse(legacy.supports_conditioning_dataset())
        self.assertTrue(legacy.uses_validation_negative_prompt())
        self.assertNotIn(PipelineTypes.IMG2IMG, legacy.PIPELINE_CLASSES)

    def test_bf16_split_and_fp8_fused_loaders(self):
        config = _config()
        prefix = "layers.0.attention."
        original = Ideogram4Transformer(config).to(torch.bfloat16)
        state = dict(original.state_dict())
        fused = state.pop(prefix + "qkv.weight")
        for part, tensor in zip("qkv", fused.chunk(3), strict=True):
            state[prefix + f"to_{part}.weight"] = tensor
        state[prefix + "to_out.0.weight"] = state.pop(prefix + "o.weight")
        loaded = _build_transformer(config, state, CPU, torch.bfloat16)
        torch.testing.assert_close(loaded.layers[0].attention.qkv.weight, fused)
        torch.testing.assert_close(loaded.layers[0].attention.o.weight, original.layers[0].attention.o.weight)
        torch.testing.assert_close(loaded.rotary_emb.inv_freq, original.rotary_emb.inv_freq)
        self.assertEqual(loaded.rotary_emb.inv_freq.dtype, torch.float32)

        state = dict(original.state_dict())
        quant, scale = quantize_weight_to_fp8(fused)
        state[prefix + "qkv.weight"], state[prefix + "qkv.weight_scale"] = quant, scale
        loaded = _build_transformer(config, state, CPU, torch.bfloat16)
        self.assertIsInstance(loaded.layers[0].attention.qkv, Fp8Linear)
        torch.testing.assert_close(loaded.layers[0].attention.qkv.weight_scale, scale)

    def test_nf4_replaces_only_serialized_quantized_linears(self):
        model = Ideogram4Transformer(_config())
        full_precision = model.layers[0].adaln_modulation

        class Linear4bit(nn.Linear):
            def __init__(self, in_features, out_features, *, bias, **kwargs):
                super().__init__(in_features, out_features, bias=bias)

        state = {
            "layers.0.adaln_modulation.weight": full_precision.weight,
            "layers.0.attention.qkv.weight.quant_state.bitsandbytes__nf4": torch.empty(0),
            "ref_latent_proj.weight.quant_state.bitsandbytes__nf4": torch.empty(0),
        }
        with mock.patch(
            "simpletuner.helpers.models.ideogram.quantized_loading._require_bitsandbytes",
            return_value=SimpleNamespace(nn=SimpleNamespace(Linear4bit=Linear4bit)),
        ):
            swap_linears_to_bnb4bit(model, torch.bfloat16, state_dict=state)
        self.assertIs(model.layers[0].adaln_modulation, full_precision)
        self.assertIsInstance(model.layers[0].attention.qkv, Linear4bit)
        self.assertIsInstance(model.ref_latent_proj, Linear4bit)

    def test_normalization_and_reference_patch_channel_order(self):
        raw = torch.arange(32 * 4 * 8, dtype=torch.float32).reshape(1, 32, 4, 8)
        packed = patchify_latents(raw, 2)
        shift, scale = get_latent_norm()
        norm = normalize_v46_latents(packed)
        torch.testing.assert_close(
            norm[0, :, 0, 0],
            (raw[0, :, :2, :2].permute(1, 2, 0).reshape(-1) - shift) / scale,
        )
        torch.testing.assert_close(normalize_v46_latents(norm, inverse=True), packed)

        tokens, positions, valid = pack_reference_batch([[packed[0], packed[0]], []], patch=2, device=CPU)
        torch.testing.assert_close(tokens[0, 0], raw[0, :, :4, :4].permute(1, 2, 0).reshape(-1))
        torch.testing.assert_close(positions[0], torch.tensor([[0, 0, 0], [0, 0, 1], [3, 3, 3], [3, 3, 4]]))
        self.assertEqual(valid.tolist(), [[True] * 4, [False] * 4])

    def test_training_packs_grouped_references_by_target_and_scores_only_outputs(self):
        model = _model()
        model.model = Ideogram4Transformer(_config())
        data = {
            "latents": torch.randn(2, 128, 2, 2),
            "noisy_latents": torch.randn(2, 128, 2, 2),
            "timesteps": torch.tensor([500.0, 250.0]),
            "prompt_embeds": torch.randn(2, 3, 16),
            "attention_mask": torch.tensor([[True, False, False], [True, True, True]]),
            "conditioning_latents": [
                torch.ones(1, 128, 2, 4),
                torch.full((1, 128, 2, 2), 2.0),
            ],
            "conditioning_latents_sample_indices": [[1], [0]],
        }
        prepared = model.prepare_batch_conditions(data, {})
        with mock.patch.object(model.model, "forward", wraps=model.model.forward) as forward:
            output = model.model_predict(prepared)["model_prediction"]
        self.assertEqual(output.shape, data["latents"].shape)
        call = forward.call_args.kwargs
        self.assertEqual(
            call["indicator"][0].tolist(),
            [
                LLM_TOKEN_INDICATOR,
                SEQUENCE_PADDING_INDICATOR,
                SEQUENCE_PADDING_INDICATOR,
                INPUT_IMAGE_LATENT_INDICATOR,
                SEQUENCE_PADDING_INDICATOR,
                *([OUTPUT_IMAGE_INDICATOR] * 4),
            ],
        )
        self.assertEqual(call["position_ids"][:, 3].tolist(), [[1, 1, 1], [3, 3, 3]])
        self.assertEqual(call["position_ids"][0, 5].tolist(), [IMAGE_POSITION_OFFSET] * 3)
        self.assertTrue((call["ref_latents"][0, 3] == 2).all())
        self.assertTrue((call["ref_latents"][1, 3:5] == 1).all())
        self.assertTrue((call["x"][:, :5] == 0).all())
        output.square().mean().backward()
        self.assertGreater(model.model.ref_latent_proj.weight.grad.abs().sum(), 0)

    def test_edit_caption_and_text_generation_prompt_do_not_share_cache_entries(self):
        model = _model(ideogram_auto_json=True)
        prompt = '{"instruction_caption":{"content_change_instructions":[]}}'
        context = {"image_paths": ["reference.png"]}
        self.assertEqual(model.convert_prompts_to_json([prompt], prompt_contexts=[context]), [prompt])
        self.assertEqual(model.text_embed_cache_context_key(context), "reference")
        self.assertIsNone(model.text_embed_cache_context_key({}))
        self.assertTrue(model.uses_image_context_dropout_caption_cache())
        self.assertFalse(model.should_precompute_dropout_caption())
        self.assertNotEqual(
            model.text_embed_cache_namespace(),
            _model("fp8").text_embed_cache_namespace(),
        )
        self.assertTrue(model._should_project_text_cache())
        raw_model = _model(model_type="full", text_embed_full_cache=True)
        self.assertFalse(raw_model._should_project_text_cache())
        self.assertNotEqual(model.text_embed_cache_namespace(), raw_model.text_embed_cache_namespace())
        custom_target_model = _model(
            model_type="lora",
            lora_type="standard",
            peft_lora_target_modules=["llm_cond_proj"],
        )
        self.assertFalse(custom_target_model._should_project_text_cache())
        tokenizer = mock.Mock(return_value={"input_ids": torch.ones(1, 2, dtype=torch.int64)})
        cfg = Ideogram4PipelineConfig(weights_repo=IDEOGRAM_46_REPOS["4.6"])
        _tokenize_prompt(tokenizer, cfg, prompt, has_reference=True)
        self.assertTrue(tokenizer.call_args.args[0].endswith("<|im_end|>\n"))
        _tokenize_prompt(tokenizer, cfg, prompt)
        self.assertTrue(tokenizer.call_args.args[0].endswith("<|im_start|>assistant\n"))

    def test_official_text_projections_load_once_without_checkpoint_shards(self):
        for flavour, component in (
            (None, "SimpleTuner/ideogram4.6-component-text-projection-bf16"),
            ("4.6", "SimpleTuner/ideogram4.6-component-text-projection-bf16"),
            ("4.6-fp8", "SimpleTuner/ideogram4.6-component-text-projection-fp8"),
            ("4.6-nf4", "SimpleTuner/ideogram4.6-component-text-projection-nf4"),
            ("fp8", "bghira/ideogram4-component-text-projection-fp8"),
            ("nf4", "bghira/ideogram4-component-text-projection-nf4"),
        ):
            with self.subTest(flavour=flavour), mock.patch.object(Ideogram4TextProjection, "from_pretrained") as load:
                model = _model(flavour)
                with mock.patch.object(model, "_load_text_projection_from_checkpoint", side_effect=AssertionError):
                    for _ in range(2):
                        projector = model._get_text_projection_component(device=CPU, dtype=torch.bfloat16)
                        self.assertIs(projector, load.return_value)
                load.assert_called_once_with(component, device=CPU, dtype=torch.bfloat16, revision=None)

    def test_text_projection_follows_transformer_and_explicit_component_overrides(self):
        model = _model(pretrained_transformer_model_name_or_path=IDEOGRAM_46_REPOS["4.6-nf4"], revision="main")
        self.assertEqual(model._text_projection_component_id(), "SimpleTuner/ideogram4.6-component-text-projection-nf4")
        model.config.pretrained_transformer_model_name_or_path = "custom/transformer"
        self.assertIsNone(model._text_projection_component_id())
        model.config.ideogram_text_projection_component = "custom/projection"
        self.assertEqual(model._text_projection_component_id(), "custom/projection")
        model.config.pretrained_text_projection_model_name_or_path = "other/projection"
        self.assertEqual(model._text_projection_component_id(), "other/projection")

    def test_projected_cache_separates_sources_but_raw_cache_is_shared(self):
        projected = {_model(flavour).text_embed_cache_namespace() for flavour in IDEOGRAM_46_REPOS}
        self.assertEqual(len(projected), len(IDEOGRAM_46_REPOS))
        self.assertEqual(_model().text_embed_cache_namespace(), _model(revision="main").text_embed_cache_namespace())
        custom = _model(ideogram_text_projection_component="other/projection")
        self.assertNotIn(custom.text_embed_cache_namespace(), projected)
        raw = {_model(flavour, text_embed_full_cache=True).text_embed_cache_namespace() for flavour in IDEOGRAM_46_REPOS}
        self.assertEqual(len(raw), 1)
        self.assertTrue(raw.isdisjoint(projected))

    def test_non_main_v46_revision_uses_matching_checkpoint(self):
        model = _model("4.6-fp8", revision="custom-branch")
        namespace = model.text_embed_cache_namespace()
        with mock.patch.object(model, "_load_text_projection_from_checkpoint") as load:
            model._get_text_projection_component(device=CPU, dtype=torch.float32)
            load.assert_called_once_with(repo_id=IDEOGRAM_46_REPOS["4.6-fp8"], device=CPU, dtype=torch.float32)
            model.config.revision = "another-branch"
            self.assertNotEqual(namespace, model.text_embed_cache_namespace())
            model._get_text_projection_component(device=CPU, dtype=torch.float32)
            self.assertEqual(load.call_count, 2)

    def test_text_cache_projection_uses_v46_checkpoint_weights(self):
        transformer = Ideogram4Transformer(_config())
        with torch.no_grad():
            transformer.llm_cond_norm.weight.copy_(torch.randn(16).abs() + 0.5)
            transformer.llm_cond_proj.weight.normal_(0.0, 0.05)
            transformer.llm_cond_proj.bias.normal_(0.0, 0.05)
        transformer.eval()
        with tempfile.TemporaryDirectory() as directory:
            transformer_dir = Path(directory) / "transformer"
            transformer_dir.mkdir()
            save_file(
                transformer.state_dict(),
                str(transformer_dir / "diffusion_pytorch_model.safetensors"),
            )
            model = _model(pretrained_model_name_or_path=directory, model_type="full")
            attention_mask = torch.tensor([[True, True, False]])
            raw_features = torch.randn(1, 3, 16) * attention_mask.unsqueeze(-1).float()
            packed = model.pack_text_embeddings_for_cache({"prompt_embeds": raw_features, "attention_mask": attention_mask})

            self.assertEqual(packed["prompt_embeds"].shape, (1, 3, 24))
            expected = transformer.llm_cond_proj(transformer.llm_cond_norm(raw_features))
            expected = expected * attention_mask.unsqueeze(-1).float()
            torch.testing.assert_close(packed["prompt_embeds"], expected)

            indicator = torch.tensor(
                [[LLM_TOKEN_INDICATOR, LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR]],
                dtype=torch.long,
            )
            with torch.no_grad():
                common = {
                    "x": torch.randn(1, 3, 128),
                    "t": torch.tensor([0.25], dtype=torch.float32),
                    "position_ids": torch.zeros(1, 3, 3, dtype=torch.long),
                    "segment_ids": torch.ones(1, 3, dtype=torch.long),
                    "indicator": indicator,
                }
                raw_output = transformer(llm_features=raw_features, **common)
                projected_output = transformer(llm_features=packed["prompt_embeds"], **common)
            torch.testing.assert_close(projected_output, raw_output, atol=1e-6, rtol=1e-5)

    def test_text_cache_projection_reads_only_needed_checkpoint_shard(self):
        transformer = Ideogram4Transformer(_config())
        state_dict = transformer.state_dict()
        projection_keys = {
            key: value for key, value in state_dict.items() if key.startswith(Ideogram4.TEXT_PROJECTION_MODULE_NAMES)
        }
        other_key = next(key for key in state_dict if key not in projection_keys)
        with tempfile.TemporaryDirectory() as directory:
            transformer_dir = Path(directory) / "transformer"
            transformer_dir.mkdir()
            shard_name = "diffusion_pytorch_model-00001-of-00002.safetensors"
            save_file(projection_keys, str(transformer_dir / shard_name))
            weight_map = {key: shard_name for key in projection_keys}
            weight_map[other_key] = "diffusion_pytorch_model-00002-of-00002.safetensors"
            with open(transformer_dir / "diffusion_pytorch_model.safetensors.index.json", "w", encoding="utf-8") as handle:
                json.dump({"weight_map": weight_map}, handle)
            model = _model(pretrained_model_name_or_path=directory, model_type="full")
            attention_mask = torch.ones(1, 3, dtype=torch.bool)
            raw_features = torch.randn(1, 3, 16)
            packed = model.pack_text_embeddings_for_cache({"prompt_embeds": raw_features, "attention_mask": attention_mask})

        expected = transformer.llm_cond_proj(transformer.llm_cond_norm(raw_features))
        self.assertEqual(packed["prompt_embeds"].shape, (1, 3, 24))
        torch.testing.assert_close(packed["prompt_embeds"], expected)

    def test_text_cache_projection_reads_fp8_checkpoint_weights(self):
        transformer = Ideogram4Transformer(_config())
        state_dict = transformer.state_dict()
        quantized, scale = quantize_weight_to_fp8(state_dict.pop("llm_cond_proj.weight"))
        state_dict["llm_cond_proj.weight"] = quantized
        state_dict["llm_cond_proj.weight_scale"] = scale
        with tempfile.TemporaryDirectory() as directory:
            transformer_dir = Path(directory) / "transformer"
            transformer_dir.mkdir()
            save_file(state_dict, str(transformer_dir / "diffusion_pytorch_model.safetensors"))
            model = _model(
                "4.6-fp8",
                pretrained_model_name_or_path=directory,
                model_type="full",
                weight_dtype=torch.float32,
            )
            attention_mask = torch.ones(1, 3, dtype=torch.bool)
            raw_features = torch.randn(1, 3, 16)
            packed = model.pack_text_embeddings_for_cache({"prompt_embeds": raw_features, "attention_mask": attention_mask})

        expected = torch.nn.functional.rms_norm(raw_features, (16,), state_dict["llm_cond_norm.weight"], 1e-6)
        dequantized = quantized.float() * scale.float().unsqueeze(1)
        expected = torch.nn.functional.linear(expected, dequantized, state_dict["llm_cond_proj.bias"])
        self.assertEqual(packed["prompt_embeds"].shape, (1, 3, 24))
        torch.testing.assert_close(packed["prompt_embeds"], expected, atol=1e-5, rtol=1e-5)

    def test_reference_validation_uses_one_transformer_pass_and_decodes_only_targets(
        self,
    ):
        model = _model()
        reference = Image.new("RGB", (32, 64))
        autoencoder = SimpleNamespace(
            encoder=lambda pixels: torch.zeros(pixels.shape[0], 64, pixels.shape[-2] // 8, pixels.shape[-1] // 8),
            decoder=lambda latents: torch.zeros(latents.shape[0], 3, latents.shape[-2] * 8, latents.shape[-1] * 8),
        )
        transformer = mock.Mock(side_effect=lambda **kwargs: torch.zeros_like(kwargs["x"]), config=_config())
        pipeline = Ideogram4Pipeline(
            conditional_transformer=transformer,
            unconditional_transformer=None,
            text_encoder=None,
            text_tokenizer=None,
            autoencoder=autoencoder,
            config=Ideogram4PipelineConfig(is_v46=True),
            device=CPU,
            dtype=torch.float32,
        )
        with mock.patch.object(
            ImageModelFoundation,
            "update_pipeline_call_kwargs",
            side_effect=lambda args: args,
        ):
            kwargs = model.update_pipeline_call_kwargs(
                {
                    "image": reference,
                    "num_inference_steps": 2,
                    "guidance_scale": 7.0,
                    "height": 32,
                    "width": 64,
                    "prompt_embeds": torch.randn(1, 3, 16),
                }
            )
        result = pipeline(**kwargs)
        self.assertEqual(result.images[0].size, (64, 32))
        self.assertEqual(transformer.call_count, 2)
        for call in transformer.call_args_list:
            self.assertEqual(call.kwargs["ref_latents"].shape, (1, 13, 512))
            self.assertEqual((call.kwargs["indicator"] == INPUT_IMAGE_LATENT_INDICATOR).sum(), 2)
