#!/usr/bin/env python3
"""Test that invalid fields are not saved to config files."""

import json
import unittest
from unittest.mock import MagicMock, patch

from simpletuner.simpletuner_sdk.server.services.training_service import build_config_bundle


class TestConfigFieldValidation(unittest.TestCase):
    """Test that only valid registry fields are saved to config."""

    @patch("simpletuner.simpletuner_sdk.server.services.training_service.get_config_store")
    @patch("simpletuner.simpletuner_sdk.server.services.training_service.get_webui_state")
    def test_invalid_fields_not_in_save_config(self, mock_state, mock_store):
        """Test that UI-only fields are excluded from save_config."""
        # Mock the store and state
        mock_store_instance = MagicMock()
        mock_store_instance.get_active_config.return_value = "test_config"
        mock_store_instance.load_config.return_value = ({}, {})
        mock_store.return_value = mock_store_instance

        mock_state_instance = MagicMock()
        mock_defaults = MagicMock()
        mock_defaults.configs_dir = "/tmp/configs"
        mock_defaults.output_dir = "/tmp/output"
        mock_state.return_value = (mock_state_instance, mock_defaults)

        # Create form data with both valid and invalid fields
        form_data = {
            "--model_family": "pixart_sigma",
            "--output_dir": "/tmp/output",
            "--model_type": "lora",
            "--optimizer": "adamw_bf16",
            "--data_backend_config": "/tmp/config.json",
            # Invalid fields that should be filtered
            "currentDataset.resolution_type": "pixel_area",
            "datasets_page_data_backend_config": "some_config.json",
            "--currentDataset.cache_dir": "cache",
        }

        bundle = build_config_bundle(form_data)

        # Check that invalid fields are NOT in save_config
        self.assertNotIn("currentDataset.resolution_type", bundle.save_config)
        self.assertNotIn("datasets_page_data_backend_config", bundle.save_config)
        self.assertNotIn("currentDataset.cache_dir", bundle.save_config)

        # Check that valid fields ARE in save_config
        self.assertIn("model_family", bundle.save_config)
        self.assertIn("output_dir", bundle.save_config)
        self.assertIn("model_type", bundle.save_config)
        self.assertIn("optimizer", bundle.save_config)

    @patch("simpletuner.simpletuner_sdk.server.services.training_service.get_config_store")
    @patch("simpletuner.simpletuner_sdk.server.services.training_service.get_webui_state")
    def test_webhook_config_preserved_in_save(self, mock_state, mock_store):
        """Test that user-provided webhook_config is properly preserved as a list."""
        # Mock the store and state
        mock_store_instance = MagicMock()
        mock_store_instance.get_active_config.return_value = "test_config"
        mock_store_instance.load_config.return_value = ({}, {})
        mock_store.return_value = mock_store_instance

        mock_state_instance = MagicMock()
        mock_defaults = MagicMock()
        mock_defaults.configs_dir = "/tmp/configs"
        mock_defaults.output_dir = "/tmp/output"
        mock_state.return_value = (mock_state_instance, mock_defaults)

        # Create form data with user-provided webhook config
        user_webhook = [{"webhook_type": "discord", "webhook_url": "https://discord.com/api/webhooks/123"}]
        form_data = {
            "--model_family": "pixart_sigma",
            "--output_dir": "/tmp/output",
            "--model_type": "lora",
            "--optimizer": "adamw_bf16",
            "--data_backend_config": "/tmp/config.json",
            "--webhook_config": json.dumps(user_webhook),
        }

        bundle = build_config_bundle(form_data)

        # User-provided webhook_config should be in save_config as a list
        self.assertIn("webhook_config", bundle.save_config)
        self.assertIsInstance(bundle.save_config["webhook_config"], list)
        self.assertEqual(len(bundle.save_config["webhook_config"]), 1)
        self.assertEqual(bundle.save_config["webhook_config"][0]["webhook_type"], "discord")

    @patch("simpletuner.simpletuner_sdk.server.services.training_service.get_config_store")
    @patch("simpletuner.simpletuner_sdk.server.services.training_service.get_webui_state")
    def test_ssl_no_verify_true_for_localhost_https(self, mock_state, mock_store):
        """Test that ssl_no_verify is True for localhost HTTPS webhooks at runtime."""
        # Mock the store and state
        mock_store_instance = MagicMock()
        mock_store_instance.get_active_config.return_value = "test_config"
        mock_store_instance.load_config.return_value = ({}, {})
        mock_store.return_value = mock_store_instance

        mock_state_instance = MagicMock()
        mock_defaults = MagicMock()
        mock_defaults.configs_dir = "/tmp/configs"
        mock_defaults.output_dir = "/tmp/output"
        mock_state.return_value = (mock_state_instance, mock_defaults)

        # Create form data
        form_data = {
            "--model_family": "pixart_sigma",
            "--output_dir": "/tmp/output",
            "--model_type": "lora",
            "--optimizer": "adamw_bf16",
            "--data_backend_config": "/tmp/config.json",
        }

        import os

        # Test with SSL enabled
        # Need to reload the module to pick up new env vars
        with patch.dict(os.environ, {"SIMPLETUNER_SSL_ENABLED": "true"}, clear=False):
            # Force re-evaluation of DEFAULT_WEBHOOK_CONFIG
            from importlib import reload

            from simpletuner.simpletuner_sdk.server.services import webhook_defaults

            reload(webhook_defaults)

            # Patch the DEFAULT_WEBHOOK_CONFIG in training_service
            with patch(
                "simpletuner.simpletuner_sdk.server.services.training_service.DEFAULT_WEBHOOK_CONFIG",
                webhook_defaults.get_default_webhook_config(),
            ):
                bundle = build_config_bundle(form_data)

                # WebUI callback with ssl_no_verify should be in complete_config (runtime)
                # not in save_config (the WebUI callback is merged at runtime, not saved)
                webhook_config = bundle.complete_config.get("--webhook_config")
                self.assertIsNotNone(webhook_config)
                self.assertIsInstance(webhook_config, list)
                self.assertTrue(len(webhook_config) > 0)
                # Find the WebUI callback webhook (uses localhost by default)
                webui_webhook = next(
                    (w for w in webhook_config if w.get("callback_url", "").startswith("https://localhost")), None
                )
                self.assertIsNotNone(webui_webhook, "WebUI callback should be in complete_config")
                self.assertTrue(webui_webhook.get("ssl_no_verify"))
                self.assertTrue(webui_webhook["callback_url"].startswith("https://"))


class TestValidationPreviewField(unittest.TestCase):
    """Ensure the validation_preview field is registered correctly."""

    def test_validation_preview_field_metadata(self):
        from simpletuner.simpletuner_sdk.server.services.field_registry.registry import FieldRegistry
        from simpletuner.simpletuner_sdk.server.services.field_registry.types import FieldType

        registry = FieldRegistry()
        field = registry.get_field("validation_preview")
        self.assertIsNotNone(field, "validation_preview field should be registered")
        self.assertEqual(field.arg_name, "--validation_preview")
        self.assertEqual(field.field_type, FieldType.CHECKBOX)
        self.assertFalse(field.default_value, "validation_preview should default to False")
        interval_field = registry.get_field("validation_preview_steps")
        self.assertIsNotNone(interval_field, "validation_preview_steps field should be registered")
        self.assertEqual(interval_field.arg_name, "--validation_preview_steps")
        self.assertEqual(interval_field.field_type, FieldType.NUMBER)
        self.assertEqual(interval_field.default_value, 1)


class TestScheduledSamplingFields(unittest.TestCase):
    def test_stride_is_an_integer_in_the_cli_and_webui_registry(self):
        import argparse

        from simpletuner.helpers.configuration.cmd_args import _add_argument_from_field
        from simpletuner.simpletuner_sdk.server.services.field_registry.registry import FieldRegistry
        from simpletuner.simpletuner_sdk.server.services.field_registry.types import FieldType

        field = FieldRegistry().get_field("scheduled_sampling_step_stride")
        self.assertEqual(field.field_type, FieldType.NUMBER)
        self.assertEqual(field.default_value, 1)
        parser = argparse.ArgumentParser()
        _add_argument_from_field(parser, field)
        self.assertEqual(parser.parse_args([]).scheduled_sampling_step_stride, 1)
        stride = parser.parse_args(["--scheduled_sampling_step_stride", "32"]).scheduled_sampling_step_stride
        self.assertIsInstance(stride, int)
        self.assertEqual(stride, 32)


class TestValidationStartFields(unittest.TestCase):
    """Ensure validation start gate fields are registered correctly."""

    def test_validate_after_field_metadata(self):
        from simpletuner.simpletuner_sdk.server.services.field_registry.registry import FieldRegistry
        from simpletuner.simpletuner_sdk.server.services.field_registry.types import FieldType, ValidationRuleType

        registry = FieldRegistry()
        for field_name, arg_name in (
            ("validate_after_step", "--validate_after_step"),
            ("validate_after_epoch", "--validate_after_epoch"),
        ):
            with self.subTest(field_name=field_name):
                field = registry.get_field(field_name)
                self.assertIsNotNone(field)
                self.assertEqual(field.arg_name, arg_name)
                self.assertEqual(field.field_type, FieldType.NUMBER)
                self.assertIsNone(field.default_value)
                min_rules = [rule for rule in field.validation_rules if rule.rule_type == ValidationRuleType.MIN]
                self.assertEqual(len(min_rules), 1)
                self.assertEqual(min_rules[0].value, 0)


class TestIrepaFields(unittest.TestCase):
    def test_sigma_scaling_is_opt_in_with_fractional_cli_values(self):
        import argparse

        from simpletuner.helpers.configuration.cmd_args import _add_argument_from_field
        from simpletuner.simpletuner_sdk.server.services.field_registry.registry import FieldRegistry

        parser = argparse.ArgumentParser()
        registry = FieldRegistry()
        for field in ("crepa_sigma_scaling", "crepa_sigma_min", "crepa_sigma_max", "crepa_sigma_floor"):
            _add_argument_from_field(parser, registry.get_field(field))
        defaults = parser.parse_args([])
        self.assertFalse(defaults.crepa_sigma_scaling)
        self.assertEqual((defaults.crepa_sigma_min, defaults.crepa_sigma_max, defaults.crepa_sigma_floor), (0.6, 0.8, 0.1))
        args = parser.parse_args(
            ["--crepa_sigma_scaling", "--crepa_sigma_min", "0.35", "--crepa_sigma_max", "0.9", "--crepa_sigma_floor", "0"]
        )
        self.assertTrue(args.crepa_sigma_scaling)
        self.assertEqual((args.crepa_sigma_min, args.crepa_sigma_max, args.crepa_sigma_floor), (0.35, 0.9, 0.0))

    def test_irepa_fields_are_model_neutral(self):
        from simpletuner.simpletuner_sdk.server.services.field_registry.registry import FieldRegistry
        from simpletuner.simpletuner_sdk.server.services.field_registry.types import FieldType

        registry = FieldRegistry()
        enabled = registry.get_field("irepa_enabled")
        alpha = registry.get_field("irepa_spatial_norm_alpha")
        kernel = registry.get_field("irepa_projector_kernel_size")

        self.assertEqual(enabled.field_type, FieldType.CHECKBOX)
        self.assertFalse(enabled.default_value)
        self.assertIsNone(enabled.model_specific)
        self.assertEqual(alpha.default_value, 0.6)
        self.assertEqual(kernel.default_value, 3)
        crepa_enabled = registry.get_field("crepa_enabled")
        self.assertEqual(len({enabled.order, alpha.order, kernel.order, crepa_enabled.order}), 4)


if __name__ == "__main__":
    unittest.main()
