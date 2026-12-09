"""Tests for model-owned field registry modules."""

import unittest

from simpletuner.simpletuner_sdk.server.services.field_registry.registry import FieldRegistry


class TestModelFieldRegistry(unittest.TestCase):
    def setUp(self):
        self.registry = FieldRegistry()

    def test_model_registry_modules_are_discovered(self):
        expected_fields = [
            "deepfloyd_validation_pipeline_mode",
            "wan_validation_load_other_stage",
            "sdxl_validation_pipeline_mode",
            "pixart_validation_pipeline_mode",
            "validation_lyrics",
            "flux_lora_target",
            "ltx_train_mode",
            "ltx2_intrinsic_conditioning",
            "ltx2_validation_pipeline_mode",
            "ideogram_auto_json",
            "sana_complex_human_instruction",
            "hidream_use_load_balancing_loss",
            "sd3_clip_uncond_behaviour",
            "krea2_reference_latents",
            "minimax_h3_reference_mode",
            "minimax_h3_target_mode",
            "minimax_h3_sparse_attention",
            "minimax_h3_sparse_block_shape",
            "minimax_h3_sparse_video_kv_fraction",
            "minimax_h3_sparse_share_heads",
            "minimax_h3_sparse_start_layer",
            "minimax_music_lm_target_frames",
            "minimax_music_lm_continuation_crop_mode",
            "minimax_music_lm_min_duration_seconds",
            "minimax_music_lm_max_duration_seconds",
        ]

        for field_name in expected_fields:
            with self.subTest(field=field_name):
                self.assertIsNotNone(self.registry.get_field(field_name))

    def test_model_specific_fields_keep_context_filtering(self):
        flux_fields = {
            field.name
            for field in self.registry.get_fields_for_tab(
                "model",
                context={
                    "model_family": "flux",
                    "model_type": "lora",
                    "i_know_what_i_am_doing": True,
                },
            )
        }
        self.assertIn("flux_lora_target", flux_fields)
        self.assertNotIn("acestep_lora_target", flux_fields)

        ace_fields = {
            field.name
            for field in self.registry.get_fields_for_tab(
                "model",
                context={
                    "model_family": "ace_step",
                    "model_type": "lora",
                },
            )
        }
        self.assertIn("acestep_lora_target", ace_fields)
        self.assertNotIn("flux_lora_target", ace_fields)

    def test_minimaxmusic_exposes_audio_validation_fields(self):
        validation_fields = {
            field.name
            for field in self.registry.get_fields_for_tab(
                "validation",
                context={
                    "model_family": "minimaxmusic",
                    "model_type": "lora",
                },
            )
        }

        self.assertIn("validation_lyrics", validation_fields)
        self.assertIn("validation_audio_duration", validation_fields)

    def test_assistant_controls_are_available_for_supported_lora_flavours(self):
        assistant_fields = {
            "assistant_lora_path",
            "assistant_lora_strength",
            "assistant_lora_inference_strength",
            "disable_assistant_lora",
        }
        for family, flavour, model_type, expected in (
            ("flux3_image", "klein", "lora", True),
            ("flux3_image", "klein-base", "lora", False),
            ("flux3_image", "klein", "full", False),
            ("ideogram", "4.6", "lora", True),
            ("ideogram", "4.6-fp8", "lora", True),
            ("ideogram", "4.6-nf4", "lora", True),
            ("ideogram", "fp8", "lora", False),
            ("ideogram", "nf4", "lora", False),
            ("ideogram", "4.6", "full", False),
        ):
            with self.subTest(family=family, flavour=flavour, model_type=model_type):
                fields = {
                    field.name
                    for field in self.registry.get_fields_for_tab(
                        "model", context={"model_family": family, "model_flavour": flavour, "model_type": model_type}
                    )
                }
                self.assertEqual(fields & assistant_fields, assistant_fields if expected else set())

    def test_minimaxmusic_exposes_continuation_geometry_fields(self):
        target_frames = self.registry.get_field("minimax_music_lm_target_frames")
        crop_mode = self.registry.get_field("minimax_music_lm_continuation_crop_mode")
        min_duration = self.registry.get_field("minimax_music_lm_min_duration_seconds")
        max_duration = self.registry.get_field("minimax_music_lm_max_duration_seconds")

        self.assertEqual(target_frames.default_value, 128)
        self.assertEqual(crop_mode.default_value, "full")
        self.assertEqual([choice["value"] for choice in crop_mode.choices], ["full", "random"])
        self.assertEqual(min_duration.default_value, 5.12)
        self.assertEqual(max_duration.default_value, 0.0)


if __name__ == "__main__":
    unittest.main()
