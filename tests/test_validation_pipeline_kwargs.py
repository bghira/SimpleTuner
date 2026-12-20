import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from PIL import Image

from simpletuner.helpers.training.validation import Validation
from simpletuner.simpletuner_sdk.server.services.prompt_library_service import PromptLibraryService


class _StrictPipeline:
    def __call__(self, prompt_embeds=None, height=None):
        return prompt_embeds, height


class _ForwardingPipeline:
    def __call__(self, *args, **kwargs):
        return kwargs


class _VideoPipeline:
    def __call__(self, num_videos_per_prompt=None):
        return num_videos_per_prompt


class _TensorLike:
    dtype = torch.long

    def __init__(self):
        self.to_kwargs = None

    def to(self, **kwargs):
        self.to_kwargs = kwargs
        return self


class ValidationPipelineKwargsTests(unittest.TestCase):
    def setUp(self):
        self.validation = Validation.__new__(Validation)

    def test_strict_pipeline_drops_unknown_kwargs(self):
        result = self.validation._filter_pipeline_kwargs_for_call(
            _StrictPipeline(),
            {
                "prompt_embeds": "embeds",
                "height": 512,
                "unknown": "drop",
            },
        )

        self.assertEqual(result, {"prompt_embeds": "embeds", "height": 512})

    def test_kwargs_pipeline_preserves_forwarded_kwargs(self):
        result = self.validation._filter_pipeline_kwargs_for_call(
            _ForwardingPipeline(),
            {
                "prompt_embeds": "embeds",
                "height": 512,
                "unknown": "kept",
            },
        )

        self.assertEqual(
            result,
            {
                "prompt_embeds": "embeds",
                "height": 512,
                "unknown": "kept",
            },
        )

    def test_image_count_kwarg_maps_to_explicit_video_count(self):
        result = self.validation._filter_pipeline_kwargs_for_call(
            _VideoPipeline(),
            {
                "num_images_per_prompt": 2,
            },
        )

        self.assertEqual(result, {"num_videos_per_prompt": 2})

    def test_explicit_video_count_takes_precedence_over_image_default(self):
        result = self.validation._filter_pipeline_kwargs_for_call(
            _VideoPipeline(), {"num_images_per_prompt": 1, "num_videos_per_prompt": 3}
        )
        self.assertEqual(result, {"num_videos_per_prompt": 3})

    def test_pipeline_options_are_unpacked_for_each_prompt_and_ema_pass(self):
        calls = []

        class Pipeline:
            def __call__(self, pixel_size=None, guidance_scale=None, custom=None):
                calls.append((pixel_size, guidance_scale, custom.pop("enabled") if custom is not None else None))
                return SimpleNamespace(images=[Image.new("RGB", (16, 16))])

        v = self.validation
        v.config = SimpleNamespace(
            model_family="test",
            weight_dtype=torch.float32,
            validation_guidance=4,
            validation_num_inference_steps=30,
            num_validation_images=1,
            validation_using_datasets=False,
            validation_randomize=True,
            validation_negative_prompt="",
            validation_guidance_real=1.0,
            validation_guidance_skip_layers=None,
            validation_no_cfg_until_timestep=None,
            use_ema=True,
            ema_validation="comparison",
        )
        v.validation_resolutions = [(32, 32)]
        v.inference_device = torch.device("cpu")
        v.preview = None
        v.model = Mock(pipeline=Pipeline(), VALIDATION_USE_AUTOCAST=False, PIXEL_PREVIEW_INPUTS={})
        v.model.uses_validation_negative_prompt.return_value = False
        v.model.supports_grounding.return_value = False
        v.model.update_pipeline_call_kwargs.side_effect = lambda kwargs: kwargs
        v.model.internal_guidance_inference_context.side_effect = lambda **kwargs: nullcontext()
        v._gather_prompt_embeds = Mock(return_value=None)
        v._set_adapter_strength = Mock()
        v.enable_ema_for_inference = Mock()
        v.disable_ema_for_inference = Mock()
        v._temporary_validation_stage_adapters = Mock(side_effect=lambda *args: nullcontext())
        v.model.run_multistage_validation.side_effect = lambda kwargs, call: call(
            v.model.pipeline, {"guidance_scale": kwargs["guidance_scale"]}
        )
        options = {"pixel_size": 8, "guidance_scale": 0, "custom": {"enabled": False}}
        entries = PromptLibraryService.parse_entries(
            {"fox": {"prompt": "A fox", "pipeline_options": options}, "tree": "A tree"}
        )
        v.validation_prompt_metadata = {"validation_shortnames": list(entries)}
        work = v._prepare_validation_work_items(list(entries.values()))
        for multistage in (False, True):
            with (
                self.subTest(multistage=multistage),
                patch("simpletuner.helpers.training.validation.StateTracker.get_args", return_value=v.config),
            ):
                calls.clear()
                v.model.supports_multistage_validation.return_value = multistage
                for item in work:
                    result = v._execute_validation_work_item(
                        item, decorated_shortname=item.shortname, validation_type="base_model"
                    )
                    self.assertTrue(result["checkpoint"])
                self.assertEqual(calls, [(8, 0, False)] * 2 + [(None, 4, None)] * 2)
                self.assertEqual(options["custom"], {"enabled": False})

    def test_minimaxh3_token_tags_move_to_inference_device(self):
        self.validation.config = SimpleNamespace(model_family="minimaxh3", weight_dtype=torch.bfloat16)
        self.validation.inference_device = torch.device("cpu")
        value = _TensorLike()

        result = self.validation._prepare_pipeline_kwarg_for_inference("text_token_tags", value)

        self.assertIs(result, value)
        self.assertEqual(value.to_kwargs, {"device": torch.device("cpu")})

    def test_pipeline_media_extraction_accepts_videos_field(self):
        videos = [["frame-1", "frame-2"]]
        result = self.validation._extract_pipeline_media(SimpleNamespace(videos=videos))

        self.assertIs(result, videos)

    def test_stitch_reference_images_on_each_video_frame(self):
        references = [Image.new("RGB", (32, 32), color) for color in ("red", "green")]
        frames = [Image.new("RGB", (32, 32), color) for color in ("blue", "yellow")]
        labels = ["input", "checkpoint"]
        result = self.validation.stitch_validation_input_image(frames, references, labels=labels)
        self.assertEqual(labels, ["input", "checkpoint"])
        self.assertEqual(len(result), len(frames))
        for actual, frame in zip(result, frames, strict=True):
            self.assertEqual(actual.size, (106, 32))
            self.assertEqual(actual.getpixel((0, 0)), references[0].getpixel((0, 0)))
            self.assertEqual(actual.getpixel((37, 0)), references[1].getpixel((0, 0)))
            self.assertEqual(actual.getpixel((74, 0)), frame.getpixel((0, 0)))

    def test_pipeline_media_extraction_prefers_video_over_audio(self):
        videos = [["frame-1", "frame-2"]]
        audio = torch.zeros(1, 48000)

        result = self.validation._extract_pipeline_media(SimpleNamespace(videos=videos, audios=None, audio=audio))

        self.assertIs(result, videos)

    def test_selective_pipeline_placement_moves_non_transformer_modules(self):
        transformer = torch.nn.Linear(1, 1)
        image_encoder = torch.nn.Linear(1, 1)
        self.validation.accelerator = SimpleNamespace(device=torch.device("cpu"))
        self.validation.model = SimpleNamespace(
            MODEL_TYPE=SimpleNamespace(value="transformer"),
            pipeline=SimpleNamespace(
                transformer=transformer,
                components={"transformer": transformer, "image_encoder": image_encoder, "scheduler": object()},
            ),
            _module_has_meta_tensors=lambda module: False,
        )

        with (
            patch.object(transformer, "to", wraps=transformer.to) as transformer_to,
            patch.object(image_encoder, "to", wraps=image_encoder.to) as image_encoder_to,
        ):
            self.validation._move_pipeline_components_except_model()

        transformer_to.assert_not_called()
        image_encoder_to.assert_called_once_with(torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
