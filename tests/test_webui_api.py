"""
API endpoint tests for WebUI routes now implemented with unittest.

Covers /api/webui/* endpoints alongside critical /web/* template views.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import APIRouter

from simpletuner.simpletuner_sdk.server import ServerMode
from simpletuner.simpletuner_sdk.server.routes import hardware, webui_state
from simpletuner.simpletuner_sdk.server.services.webui_state import WebUIDefaults, WebUIStateStore
from tests.unittest_support import APITestCase, create_router_client


class _WebUIBaseTestCase(APITestCase, unittest.TestCase):
    """Isolate UI state and use the full trainer app for integration cases."""

    routers: tuple[APIRouter, ...] = ()

    def setUp(self) -> None:
        super().setUp()
        self._home_tmpdir = tempfile.TemporaryDirectory()
        self.temp_dir = Path(self._home_tmpdir.name)

        # Patch HOME so the state store persists underneath the temp root.
        self._home_patch = patch.dict(os.environ, {"HOME": str(self.temp_dir)}, clear=False)
        self._home_patch.start()

        self.state_store = WebUIStateStore()

        # Patch the route-level state store singleton to use our in-memory instance.
        self._store_patch = patch(
            "simpletuner.simpletuner_sdk.server.routes.webui_state.WebUIStateStore",
            return_value=self.state_store,
        )
        self._store_patch.start()

        self.client = create_router_client(*self.routers) if self.routers else self.create_test_client(ServerMode.TRAINER)

    def tearDown(self) -> None:
        self.client.close()
        self._store_patch.stop()
        self._home_patch.stop()
        super().tearDown()
        self._home_tmpdir.cleanup()


class WebUIStateAPITestCase(_WebUIBaseTestCase):
    """Test /api/webui state management endpoints."""

    routers = (webui_state.router, hardware.router)

    def setUp(self) -> None:
        super().setUp()
        # Set up valid default directories for all tests
        self.default_configs_dir = str(self.temp_dir / "default_configs")
        self.default_output_dir = str(self.temp_dir / "default_output")

        # Create the directories
        os.makedirs(self.default_configs_dir, exist_ok=True)
        os.makedirs(self.default_output_dir, exist_ok=True)

        # Save default state
        defaults = WebUIDefaults(configs_dir=self.default_configs_dir, output_dir=self.default_output_dir)
        self.state_store.save_defaults(defaults)

    def test_get_webui_state(self) -> None:
        # Use temp directories
        configs_dir = str(self.temp_dir / "configs")
        output_dir = str(self.temp_dir / "output")

        # Create the directories
        os.makedirs(configs_dir, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)

        defaults = WebUIDefaults(configs_dir=configs_dir, output_dir=output_dir)
        self.state_store.save_defaults(defaults)

        response = self.client.get("/api/webui/state")
        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertIn("defaults", data)
        self.assertIn("onboarding", data)
        self.assertEqual(data["defaults"]["configs_dir"], configs_dir)
        self.assertEqual(data["defaults"]["output_dir"], output_dir)
        accelerate_step = next((s for s in data["onboarding"]["steps"] if s["id"] == "accelerate_defaults"), None)
        self.assertIsNotNone(accelerate_step)
        self.assertTrue(accelerate_step["required"])

    def test_update_onboarding_step(self) -> None:
        # Use a path within our temp directory that can actually be created
        test_configs_dir = str(self.temp_dir / "user_configs")

        response = self.client.post(
            "/api/webui/onboarding/steps/default_configs_dir",
            json={"value": test_configs_dir},
        )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        step = next((s for s in data["onboarding"]["steps"] if s["id"] == "default_configs_dir"), None)
        self.assertIsNotNone(step)
        self.assertEqual(step["value"], os.path.abspath(os.path.expanduser(test_configs_dir)))
        self.assertTrue(step["is_complete"])

    def test_update_onboarding_invalid_step(self) -> None:
        response = self.client.post("/api/webui/onboarding/steps/invalid_step", json={"value": "test"})
        self.assertEqual(response.status_code, 404)
        self.assertIn("Unknown onboarding step", response.json()["detail"])

    def test_update_onboarding_empty_required_value(self) -> None:
        response = self.client.post(
            "/api/webui/onboarding/steps/default_configs_dir",
            json={"value": ""},
        )
        self.assertEqual(response.status_code, 422)
        self.assertIn("required", response.json()["detail"])

    def test_reset_onboarding(self) -> None:
        self.state_store.record_onboarding_step("test_step", 1, "value")
        response = self.client.post("/api/webui/onboarding/reset")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["onboarding"]["overlay_required"])
        completed_steps = [s for s in data["onboarding"]["steps"] if s["is_complete"]]
        self.assertEqual(len(completed_steps), 0)

    def test_update_defaults(self) -> None:
        # Use temp directories
        configs_dir = str(self.temp_dir / "configs")
        output_dir = str(self.temp_dir / "output")

        # Create the directories
        os.makedirs(configs_dir, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)

        # Create the config file that active_config points to
        config_dir = Path(configs_dir) / "new-config"
        config_dir.mkdir(parents=True, exist_ok=True)
        config_file = config_dir / "config.json"
        config_file.write_text('{"test": "config"}')

        response = self.client.post(
            "/api/webui/defaults/update",
            json={
                "configs_dir": configs_dir,
                "output_dir": output_dir,
                "active_config": "new-config",
                "accelerate_overrides": {"mode": "manual", "device_ids": [0, 1], "manual_count": 4},
            },
        )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["defaults"]["configs_dir"], os.path.abspath(configs_dir))
        self.assertEqual(data["defaults"]["output_dir"], os.path.abspath(output_dir))
        self.assertEqual(data["defaults"]["active_config"], "new-config")
        overrides = data["defaults"].get("accelerate_overrides", {})
        self.assertEqual(overrides.get("mode"), "manual")
        self.assertEqual(overrides.get("device_ids"), [0, 1])
        self.assertEqual(overrides.get("manual_count"), 4)

    def test_validation_history_limit_is_admin_only_and_applies_after_save(self):
        from simpletuner.simpletuner_sdk.server.services import event_store
        from simpletuner.simpletuner_sdk.server.services.callback_service import CallbackService

        endpoint = "/api/webui/defaults/update"
        user = Mock(is_admin=False)
        self.client.app.dependency_overrides[webui_state.get_current_user] = lambda: user
        service = CallbackService(event_store.EventStore())
        for step in (1, 2):
            service.handle_incoming({"type": "training.validation", "step": step, "images": ["lake"]}, record_only=True)
        with patch.object(webui_state, "get_default_callback_service", return_value=service):
            self.assertEqual(self.client.post(endpoint, json={"validation_history_steps": 1}).status_code, 403)
            user.is_admin = True
            for invalid in (0, 501, 1.5, True, "bad"):
                response = self.client.post(endpoint, json={"validation_history_steps": invalid})
                self.assertEqual(response.status_code, 422, invalid)
            self.assertEqual(self.state_store.load_defaults().validation_history_steps, 32)
            self.assertEqual(len(service.stream_since(-1)), 2)
            response = self.client.post(endpoint, json={"validation_history_steps": 1})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["resolved_defaults"]["validation_history_steps"], 1)
            self.assertEqual([event.data["global_step"] for event in service.stream_since(-1)], [2])
        with patch.object(event_store, "_default_store", None):
            self.assertEqual(event_store.get_default_store().validation_history_steps, 1)

    def test_only_admins_can_change_admin_tab_visibility(self) -> None:
        user = Mock(is_admin=False)
        self.client.app.dependency_overrides[webui_state.get_current_user] = lambda: user
        for is_admin in (False, True):
            with self.subTest(is_admin=is_admin):
                user.is_admin = is_admin
                response = self.client.post("/api/webui/defaults/update", json={"admin_tab_enabled": False})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(self.state_store.load_defaults().admin_tab_enabled, not is_admin)

    def test_settings_validate_upload_consent_and_keep_it_on_unrelated_updates(self) -> None:
        endpoint = "/api/webui/defaults/update"
        for consent in ("deny", "allow", "ask"):
            response = self.client.post(endpoint, json={"cloud_data_consent": consent})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["resolved_defaults"]["cloud_data_consent"], consent)
            self.client.post(endpoint, json={"event_stream_enabled": False})
            self.assertEqual(self.state_store.load_defaults().cloud_data_consent, consent)
        self.assertEqual(self.client.post(endpoint, json={"cloud_data_consent": "invalid"}).status_code, 422)
        self.assertEqual(self.state_store.load_defaults().cloud_data_consent, "ask")

    def test_clearing_output_directory_restores_the_default(self) -> None:
        response = self.client.post("/api/webui/defaults/update", json={"output_dir": ""})
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(self.state_store.load_defaults().output_dir)
        self.assertEqual(response.json()["resolved_defaults"]["output_dir__source"], "fallback")

    def test_update_defaults_partial(self) -> None:
        # Use temp directories
        old_configs_dir = str(self.temp_dir / "old_configs")
        old_output_dir = str(self.temp_dir / "old_output")
        new_configs_dir = str(self.temp_dir / "new_configs")

        # Create the directories
        os.makedirs(old_configs_dir, exist_ok=True)
        os.makedirs(old_output_dir, exist_ok=True)
        os.makedirs(new_configs_dir, exist_ok=True)

        # Create the config file that active_config points to in old directory
        old_config_dir = Path(old_configs_dir) / "old-config"
        old_config_dir.mkdir(parents=True, exist_ok=True)
        old_config_file = old_config_dir / "config.json"
        old_config_file.write_text('{"test": "old-config"}')

        # Also create the same config file in the new directory so validation passes
        new_config_dir = Path(new_configs_dir) / "old-config"
        new_config_dir.mkdir(parents=True, exist_ok=True)
        new_config_file = new_config_dir / "config.json"
        new_config_file.write_text('{"test": "old-config"}')

        defaults = WebUIDefaults(configs_dir=old_configs_dir, output_dir=old_output_dir, active_config="old-config")
        self.state_store.save_defaults(defaults)

        response = self.client.post("/api/webui/defaults/update", json={"configs_dir": new_configs_dir})

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["defaults"]["configs_dir"], os.path.abspath(new_configs_dir))
        self.assertEqual(data["defaults"]["output_dir"], os.path.abspath(old_output_dir))
        self.assertEqual(data["defaults"]["active_config"], "old-config")

    def test_gpu_inventory_endpoint_returns_payload(self) -> None:
        response = self.client.get("/api/hardware/gpus")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("count", data)
        self.assertIn("optimal_processes", data)


class WebUIRoutesTestCase(_WebUIBaseTestCase):
    """Test /web/* template rendering routes."""

    def test_web_root_redirects_to_trainer(self) -> None:
        response = self.client.get("/web/", follow_redirects=False)
        self.assertEqual(response.status_code, 307)
        self.assertEqual(response.headers["location"], "/web/trainer")

    def test_web_trainer_page(self) -> None:
        response = self.client.get("/web/trainer")
        self.assertEqual(response.status_code, 200)
        self.assertIn("SimpleTuner", response.text)

    def test_cloud_tab_visible_by_default(self) -> None:
        response = self.client.get("/web/trainer")
        self.assertEqual(response.status_code, 200)
        self.assertIn('data-tab="cloud"', response.text)

    def test_cloud_tab_hidden_only_when_explicitly_disabled(self) -> None:
        defaults = WebUIDefaults(cloud_tab_enabled=False)
        self.state_store.save_defaults(defaults)

        response = self.client.get("/web/trainer")
        self.assertEqual(response.status_code, 200)
        self.assertNotIn('data-tab="cloud"', response.text)

        defaults.cloud_tab_enabled = True
        self.state_store.save_defaults(defaults)

        response = self.client.get("/web/trainer")
        self.assertEqual(response.status_code, 200)
        self.assertIn('data-tab="cloud"', response.text)

    def test_trainer_tabs_basic(self) -> None:
        defaults = WebUIDefaults(configs_dir="/test/configs", output_dir="/test/output")
        self.state_store.save_defaults(defaults)

        response = self.client.get("/web/trainer/tabs/basic")
        self.assertEqual(response.status_code, 200)

    def test_trainer_tabs_model(self) -> None:
        response = self.client.get("/web/trainer/tabs/model")
        self.assertEqual(response.status_code, 200)
        self.assertTrue("Model" in response.text)

    def test_trainer_tabs_training(self) -> None:
        response = self.client.get("/web/trainer/tabs/training")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Training", response.text)

    def test_trainer_tabs_advanced_removed(self) -> None:
        """Advanced tab was removed, should return 404."""
        response = self.client.get("/web/trainer/tabs/advanced")
        self.assertEqual(response.status_code, 404)

    def test_trainer_tabs_datasets(self) -> None:
        response = self.client.get("/web/trainer/tabs/datasets")
        self.assertEqual(response.status_code, 200)

    def test_trainer_tabs_environments(self) -> None:
        response = self.client.get("/web/trainer/tabs/environments")
        self.assertEqual(response.status_code, 200)

    def test_datasets_new_modal(self) -> None:
        response = self.client.get("/web/datasets/new")
        self.assertLess(response.status_code, 500)

    def test_trainer_tabs_users(self) -> None:
        """Users tab renders the admin panel for user management."""
        response = self.client.get("/web/trainer/tabs/users")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Manage Users", response.text)

    def test_trainer_tabs_notifications(self) -> None:
        """Notifications tab renders the notifications panel."""
        response = self.client.get("/web/trainer/tabs/notifications")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Notifications", response.text)

    def test_trainer_tabs_quotas(self) -> None:
        """Quotas tab renders the quotas management panel."""
        response = self.client.get("/web/trainer/tabs/quotas")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Quotas", response.text)


class TrainingAPITestCase(_WebUIBaseTestCase):
    """Test training control API endpoints."""

    def setUp(self) -> None:
        super().setUp()
        # Set up valid default directories for all tests
        self.default_configs_dir = str(self.temp_dir / "configs")
        self.default_output_dir = str(self.temp_dir / "output")

        # Create the directories
        os.makedirs(self.default_configs_dir, exist_ok=True)
        os.makedirs(self.default_output_dir, exist_ok=True)

        # Save default state
        defaults = WebUIDefaults(configs_dir=self.default_configs_dir, output_dir=self.default_output_dir)
        self.state_store.save_defaults(defaults)

    def test_run_offers_replicate_only_with_credentials_and_submission_permission(self):
        from unittest.mock import AsyncMock

        from simpletuner.simpletuner_sdk.server.routes import training
        from simpletuner.simpletuner_sdk.server.services.cloud import credential_resolver, secrets
        from simpletuner.simpletuner_sdk.server.services.cloud.auth.models import User

        environment = training.training_service.get_config_store().get_active_config() or "default"
        with (
            patch.object(training, "_launch_workers", return_value=[]),
            patch.object(credential_resolver, "get_credential_resolver") as resolver,
            patch.object(secrets, "get_secrets_manager") as manager,
            patch.object(User, "has_permission", autospec=True) as permitted,
        ):
            for personal, shared, allowed, expected in (
                (None, None, True, False),
                ("personal", None, True, True),
                (None, "shared", True, True),
                ("personal", "shared", False, False),
            ):
                with self.subTest(personal=personal, shared=shared, allowed=allowed):
                    resolver.return_value.get_replicate_credential_name = AsyncMock(return_value=personal)
                    manager.return_value.get_replicate_token.return_value = shared
                    permitted.side_effect = lambda user, permission: permission != "job.submit" or allowed
                    response = self.client.get("/api/training/launch-workers", params={"environment": environment})
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["replicate_available"], expected)
                    self.assertEqual(response.json()["workers"], [])

    def test_validate_config(self) -> None:
        form_data = {"--model_type": "lora", "--model_family": "flux", "--resolution": "1024"}
        response = self.client.post("/api/training/validate", data=form_data)
        self.assertEqual(response.status_code, 200)
        self.assertIn("alert", response.text)

    def _valid_training_form(self) -> dict[str, str]:
        return {
            "--model_family": "flux",
            "--model_type": "lora",
            "--lora_rank": "16",
            "--num_train_epochs": "1",
            "--max_train_steps": "0",
            "--pretrained_model_name_or_path": "fixture/model",
            "--output_dir": self.default_output_dir,
            "--tracker_project_name": "validation-fixture",
        }

    def test_htmx_validation_success_clears_the_inline_result_and_sets_a_toast(self) -> None:
        response = self.client.post(
            "/api/training/validate", headers={"HX-Request": "true"}, data=self._valid_training_form()
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, "")
        self.assertEqual(response.headers.get("X-Success-Message"), "Configuration valid. Ready to train.")

    def test_htmx_validation_issues_remain_inline_without_a_success_toast(self) -> None:
        for form_change, expected_alert in (
            ({"--num_train_epochs": "0"}, "alert-danger"),
            ({"--model_family": "unknown-fixture"}, "alert-warning"),
        ):
            with self.subTest(expected_alert=expected_alert):
                response = self.client.post(
                    "/api/training/validate", headers={"HX-Request": "true"}, data=self._valid_training_form() | form_change
                )
                self.assertEqual(response.status_code, 200)
                self.assertIn(expected_alert, response.text)
                self.assertNotIn("X-Success-Message", response.headers)

    def test_legacy_validation_keeps_the_success_response_body(self) -> None:
        response = self.client.post("/api/training/configuration/check", data=self._valid_training_form())

        self.assertEqual(response.status_code, 200)
        self.assertIn("Configuration Valid", response.text)
        self.assertNotIn("X-Success-Message", response.headers)

    def test_save_training_config(self) -> None:
        form_data = {"--model_type": "lora", "--output_dir": "/test/output"}
        with patch("simpletuner.simpletuner_sdk.api_state.APIState.set_state"):
            response = self.client.post("/api/training/config", data=form_data)
            self.assertEqual(response.status_code, 200)
            self.assertIn("Configuration saved", response.text)

    def test_start_validates_before_local_launch_or_worker_review(self) -> None:
        from simpletuner.simpletuner_sdk.server.routes import queue, training

        with (
            patch.object(training, "_launch_workers", return_value=[]),
            patch.object(training, "resolve_worker_group", return_value=[Mock()]),
            patch.object(training, "review_worker_launch") as review,
            patch.object(queue, "submit_selected_worker_job") as submit,
            patch.object(training.training_service, "start_training_job") as local,
        ):
            for target, launch in (("local", "review"), ("worker-1", "review"), ("worker-1", "{}")):
                with self.subTest(target=target, launch=launch):
                    response = self.client.post(
                        "/api/training/start",
                        headers={"X-Training-Destination": target, "X-Worker-Launch": launch},
                        data=self._valid_training_form() | {"--max_train_steps": "5"},
                    )
                    self.assertIn("num_train_epochs and max_train_steps cannot both be set", response.text)
                    self.assertIn("alert-danger", response.text)
                    self.assertEqual(response.headers["X-Launch-Error"], "1")
            local.assert_not_called()
            review.assert_not_awaited()
            submit.assert_not_awaited()

    def test_start_shows_warnings_without_blocking_or_repeating_launch(self) -> None:
        from simpletuner.simpletuner_sdk.server.routes import training

        with patch.object(training.training_service, "start_training_job") as local:
            local.return_value.status = "running"
            local.return_value.job_id = "local-job"
            response = self.client.post(
                "/api/training/start",
                headers={"X-Training-Destination": "local"},
                data=self._valid_training_form() | {"--model_family": "unknown<fixture>"},
            )
            self.assertIn("alert-warning", response.text)
            self.assertIn("unknown&lt;fixture&gt;", response.text)
            self.assertIn('data-local-training-started="local-job"', response.text)
            local.assert_called_once()

    def test_start_training(self) -> None:
        from simpletuner.simpletuner_sdk.server.routes import training

        with (
            patch.object(training, "_launch_workers", return_value=[]),
            patch.object(training.training_service, "start_training_job") as local,
        ):
            response = self.client.post("/api/training/start", headers={"X-Training-Destination": "worker-disconnected"})
            self.assertIn("selected worker is unavailable", response.text)
            local.assert_not_called()
            local.return_value.status = "running"
            local.return_value.job_id = "local-job"
            for target in (None, "local", "local-only"):
                with self.subTest(target=target):
                    response = self.client.post(
                        "/api/training/start",
                        headers={"X-Training-Destination": target} if target else {},
                        data={"--tracker_project_name": "edited", "--output_dir": "/test/output", "--num_train_epochs": "1"},
                    )
                    self.assertIn('hidden data-local-training-started="local-job"', response.text)
                    self.assertNotIn("alert-info", response.text)
                    self.assertEqual(local.call_args.args[0]["--tracker_project_name"], "edited")
            self.assertEqual(local.call_count, 3)

    def test_local_only_launch_requires_fresh_worker_choices(self) -> None:
        from simpletuner.simpletuner_sdk.server.routes import training

        store = training.training_service.get_config_store()
        environment = store.get_active_config()
        with (
            patch.object(training, "_launch_workers", return_value=[]) as inventory,
            patch.object(training.training_service, "start_training_job") as local,
        ):
            store.save_worker_defaults(environment, ["saved-worker"])
            changed_defaults = self.client.post("/api/training/start", headers={"X-Training-Destination": "local-only"})
            self.assertIn("Run again to choose a destination", changed_defaults.text)
            store.save_worker_defaults(environment, [])
            inventory.return_value = [object()]
            new_worker = self.client.post("/api/training/start", headers={"X-Training-Destination": "local-only"})
            self.assertIn("Run again to choose a destination", new_worker.text)
            local.assert_not_called()

    def test_cancel_addresses_only_an_active_local_target(self) -> None:
        from simpletuner.simpletuner_sdk.server.routes import training

        targets = [{"job_id": "local", "worker_id": None}, {"job_id": "remote", "worker_id": "w1"}]
        with (
            patch.object(training, "_manual_targets", return_value=targets),
            patch.object(training.training_service, "terminate_training_job", return_value=True) as terminate,
        ):
            for job_id in ("finished", "remote"):
                response = self.client.post("/api/training/cancel", data={"job_id": job_id})
                self.assertIn("No Active Training", response.text)
            terminate.assert_not_called()
            response = self.client.post("/api/training/cancel", data={"job_id": "local"})
            self.assertIn("Training Cancelled", response.text)
            terminate.assert_called_once_with("local", status="cancelled", clear_job_id=True)

    def test_stop_training(self) -> None:
        with patch("simpletuner.simpletuner_sdk.api_state.APIState.get_state") as mock_get:
            with patch("simpletuner.simpletuner_sdk.server.routes.training.process_keeper") as mock_pk:
                mock_get.return_value = "test-job-id"
                mock_pk.terminate_process = Mock()
                response = self.client.post("/api/training/stop")
                self.assertEqual(response.status_code, 200)
                if mock_pk.terminate_process.called:
                    mock_pk.terminate_process.assert_called_with("test-job-id")

    def test_get_training_status(self) -> None:
        with patch("simpletuner.simpletuner_sdk.api_state.APIState.get_state") as mock_get:
            mock_get.side_effect = lambda key, default=None: {
                "training_status": "running",
                "current_job_id": "test-job",
                "training_config": {"--model_type": "lora"},
            }.get(key, default)

            response = self.client.get("/api/training/status")
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["status"], "running")
            self.assertEqual(data["job_id"], "test-job")
            self.assertEqual(data["config"]["--model_type"], "lora")


class ConfigIntegrationTestCase(_WebUIBaseTestCase):
    """Test integration between configs and WebUI state."""

    def test_active_config_loads_in_basic_tab(self) -> None:
        mock_store = Mock()
        mock_store.get_active_config.return_value = "test-config"
        mock_store.load_config.return_value = (
            {
                "--job_id": "my-model",
                "--output_dir": "/path/to/output",
                "--pretrained_model_name_or_path": "jimmycarter/LibreFlux-SimpleTuner",
            },
            Mock(),
        )

        defaults = WebUIDefaults(configs_dir="/configs", output_dir="/default/output")
        self.state_store.save_defaults(defaults)

        with (
            patch(
                "simpletuner.simpletuner_sdk.server.services.config_store.ConfigStore",
                return_value=mock_store,
            ),
            patch(
                "simpletuner.simpletuner_sdk.server.dependencies.common._load_active_config_cached",
                return_value=mock_store.load_config.return_value[0],
            ),
        ):
            response = self.client.get("/web/trainer/tabs/basic")

        self.assertEqual(response.status_code, 200)


class WebUICollapsedSectionsAPITestCase(_WebUIBaseTestCase):
    """Test /api/webui/ui-state/collapsed-sections/* endpoints."""

    routers = (webui_state.router,)

    def test_get_collapsed_sections_empty_by_default(self) -> None:
        """Test that GET returns empty dict when no state exists."""
        response = self.client.get("/api/webui/ui-state/collapsed-sections/basic")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data, {})

    def test_checkpoint_inference_settings_persist(self) -> None:
        response = self.client.get("/api/webui/ui-state/checkpoint-inference")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"filename_style": "descriptive", "keep_loaded": False, "streaming_preview": False},
        )

        response = self.client.post(
            "/api/webui/ui-state/checkpoint-inference",
            json={"filename_style": "prompt", "keep_loaded": True, "streaming_preview": True},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"filename_style": "prompt", "keep_loaded": True, "streaming_preview": True},
        )

        response = self.client.get("/api/webui/ui-state/checkpoint-inference")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"filename_style": "prompt", "keep_loaded": True, "streaming_preview": True},
        )

    def test_checkpoint_inference_settings_reject_unknown_filename_style(self) -> None:
        response = self.client.post(
            "/api/webui/ui-state/checkpoint-inference",
            json={"filename_style": "unknown"},
        )

        self.assertEqual(response.status_code, 422)

    def test_training_metrics_layout_settings_persist(self) -> None:
        response = self.client.get("/api/webui/ui-state/training-metrics")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"templates": [], "environments": {}})

        payload = {
            "templates": [
                {
                    "name": "Loss",
                    "charts": [
                        {
                            "kind": "scalar",
                            "name": "Training metrics",
                            "metrics": ["train_loss"],
                            "smoothing": 0.25,
                        }
                    ],
                }
            ],
            "environments": {
                "sdxl-test": {
                    "template": "Loss",
                    "xAxis": "minutes",
                    "showTimestepChart": True,
                    "mediaPanelCollapsed": True,
                    "charts": [
                        {
                            "kind": "scalar",
                            "name": "Training metrics",
                            "metrics": ["train_loss", "loss/val"],
                            "smoothing": 0.5,
                        }
                    ],
                }
            },
        }

        response = self.client.post("/api/webui/ui-state/training-metrics", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), payload)

        response = self.client.get("/api/webui/ui-state/training-metrics")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), payload)

    def test_save_and_get_collapsed_sections(self) -> None:
        """Test POST saves sections and GET retrieves them."""
        sections = {"section1": True, "section2": False, "section3": True}

        # Save sections
        response = self.client.post("/api/webui/ui-state/collapsed-sections/basic", json={"sections": sections})

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertIn("basic", data["message"])

        # Retrieve sections
        response = self.client.get("/api/webui/ui-state/collapsed-sections/basic")

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data, sections)

    def test_save_collapsed_sections_for_multiple_tabs(self) -> None:
        """Test saving sections for multiple tabs independently."""
        basic_sections = {"section1": True, "section2": False}
        model_sections = {"section_a": False, "section_b": True}

        # Save for basic tab
        response = self.client.post("/api/webui/ui-state/collapsed-sections/basic", json={"sections": basic_sections})
        self.assertEqual(response.status_code, 200)

        # Save for model tab
        response = self.client.post("/api/webui/ui-state/collapsed-sections/model", json={"sections": model_sections})
        self.assertEqual(response.status_code, 200)

        # Verify basic tab
        response = self.client.get("/api/webui/ui-state/collapsed-sections/basic")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), basic_sections)

        # Verify model tab
        response = self.client.get("/api/webui/ui-state/collapsed-sections/model")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), model_sections)

    def test_update_collapsed_sections_replaces_previous(self) -> None:
        """Test that updating sections replaces previous values."""
        # Save initial state
        initial_sections = {"section1": True, "section2": False}
        response = self.client.post("/api/webui/ui-state/collapsed-sections/basic", json={"sections": initial_sections})
        self.assertEqual(response.status_code, 200)

        # Update with new state
        updated_sections = {"section1": False, "section3": True}
        response = self.client.post("/api/webui/ui-state/collapsed-sections/basic", json={"sections": updated_sections})
        self.assertEqual(response.status_code, 200)

        # Verify updated state
        response = self.client.get("/api/webui/ui-state/collapsed-sections/basic")
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertEqual(data, updated_sections)
        self.assertFalse(data["section1"])
        self.assertNotIn("section2", data)
        self.assertTrue(data["section3"])

    def test_save_empty_sections(self) -> None:
        """Test that empty sections dict can be saved."""
        response = self.client.post("/api/webui/ui-state/collapsed-sections/basic", json={"sections": {}})

        self.assertEqual(response.status_code, 200)

        # Verify it was saved
        response = self.client.get("/api/webui/ui-state/collapsed-sections/basic")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {})

    def test_save_collapsed_sections_invalid_payload(self) -> None:
        """Test that invalid payload returns 422."""
        # Missing 'sections' key
        response = self.client.post("/api/webui/ui-state/collapsed-sections/basic", json={"invalid": "data"})

        self.assertEqual(response.status_code, 422)

    def test_tab_name_with_special_characters(self) -> None:
        """Test tab names with hyphens and underscores work correctly."""
        sections = {"section1": True}

        # Test with hyphen
        response = self.client.post("/api/webui/ui-state/collapsed-sections/advanced-settings", json={"sections": sections})
        self.assertEqual(response.status_code, 200)

        response = self.client.get("/api/webui/ui-state/collapsed-sections/advanced-settings")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), sections)

        # Test with underscore
        response = self.client.post("/api/webui/ui-state/collapsed-sections/model_config", json={"sections": sections})
        self.assertEqual(response.status_code, 200)

        response = self.client.get("/api/webui/ui-state/collapsed-sections/model_config")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), sections)

    def test_persistence_across_requests(self) -> None:
        """Test that state persists across multiple GET requests."""
        sections = {"section1": True, "section2": False}

        # Save sections
        response = self.client.post("/api/webui/ui-state/collapsed-sections/basic", json={"sections": sections})
        self.assertEqual(response.status_code, 200)

        # Make multiple GET requests
        for _ in range(3):
            response = self.client.get("/api/webui/ui-state/collapsed-sections/basic")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), sections)


if __name__ == "__main__":
    unittest.main()
