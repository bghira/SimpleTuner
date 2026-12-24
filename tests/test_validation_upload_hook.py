import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

from simpletuner.helpers.training.validation import Validation, ValidationAbortedException


class ValidationUploadHookTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.validation = Validation.__new__(Validation)
        validation = self.validation
        validation.config = SimpleNamespace(
            output_dir=self.directory.name,
            post_upload_script='notify "{local_checkpoint_path}" "{remote_checkpoint_path}" {global_step}',
            validation_method="simpletuner-local",
        )
        validation.accelerator = SimpleNamespace(is_main_process=True)
        validation.publishing_manager = None
        validation.deepspeed = False
        validation.global_step = 7
        validation._pending_epoch_validation = None
        validation.validation_prompt_metadata = {"validation_prompts": ["a cat"]}
        validation.validation_image_inputs = None
        validation.validation_video_paths = {}
        validation.validation_adapter_runs = [None]
        validation.evaluation_result = None
        validation.model = SimpleNamespace(pipeline=object())
        for name in (
            "_update_state",
            "_check_abort",
            "setup_pipeline",
            "setup_scheduler",
            "finalize_validation",
            "clean_pipeline",
            "_log_adapter_run",
        ):
            setattr(validation, name, MagicMock())
        validation._use_distributed_validation = MagicMock(return_value=False)
        validation.should_perform_intermediary_validation = MagicMock(return_value=False)
        validation._temporary_validation_adapters = MagicMock(side_effect=lambda _: nullcontext())
        validation.process_prompts = MagicMock(side_effect=self.generate)
        self.submit = self.enterContext(patch("simpletuner.helpers.training.script_runner.submit_script"))
        self.get_webhook = self.enterContext(
            patch("simpletuner.helpers.training.validation.StateTracker.get_webhook_handler", return_value=None)
        )
        self.enterContext(patch("simpletuner.helpers.training.validation.reclaim_memory"))

    def generate(self, **kwargs):
        artifact = Path(self.directory.name) / "validation.png"
        artifact.write_bytes(b"generated")
        kwargs["image_accumulator"]["prompt"] = [artifact]

    def run_validation(self, **kwargs):
        return self.validation.run_validations(step=7, force_evaluation=True, **kwargs)

    def test_progress_times_whole_prompts_across_resolutions_and_adapters(self):
        webhook = self.get_webhook.return_value = MagicMock()
        self.validation.validation_adapter_runs = [None, None]
        self.validation.validation_image_inputs = ["first", "second"]
        self.validation.model.NAME = "test"
        self.validation._use_context_parallel_validation = MagicMock(return_value=False)
        self.validation._should_publish_validation_payloads = MagicMock(return_value=True)
        self.validation._apply_serialised_validation_result = MagicMock()
        self.validation._log_validations_to_trackers = MagicMock()
        del self.validation.process_prompts
        now = 0
        times = iter([(1, 9), (2, 98), (1, 9), (1, 9)])

        def generate(**kwargs):
            nonlocal now
            for seconds in next(times):
                now += seconds

        self.validation._execute_validation_work_item = generate
        with patch("simpletuner.helpers.training.validation.time") as clock:
            clock.monotonic.side_effect = lambda: now
            self.run_validation()
        stages = [c.kwargs for c in webhook.send_lifecycle_stage.call_args_list]
        self.assertEqual(stages[-1]["stage_status"], "completed")
        self.assertEqual(
            [stage["progress_metrics"] for stage in stages[1:-1]],
            [{"prompts_completed": n, "prompts_total": 4} for n in range(5)],
        )
        self.assertEqual([stage["eta_seconds"] for stage in stages[1:-1]], [None, 30, 20, 10, 0])

    def test_sample_timing_only_fires_once_for_a_round_with_generated_media(self):
        sampled = MagicMock()
        self.validation.validation_adapter_runs = [None, None]
        self.run_validation(on_samples_generated=sampled)
        sampled.assert_called_once_with(7)
        sampled.reset_mock()
        self.run_validation(skip_execution=True, on_samples_generated=sampled)
        self.validation.accelerator.is_main_process = False
        self.validation._use_distributed_validation.return_value = True
        self.run_validation(on_samples_generated=sampled)
        self.validation.accelerator.is_main_process = True
        self.validation.process_prompts.side_effect = None
        self.run_validation(on_samples_generated=sampled)
        self.validation.model.pipeline = None
        self.run_validation(on_samples_generated=sampled)
        sampled.assert_not_called()

    def test_manual_validation_runs_hook_without_provider_or_checkpoint_after_completion(self):
        def submitted(command):
            self.assertTrue((Path(self.directory.name) / "validation.png").exists())
            self.validation.finalize_validation.assert_called_once_with("intermediary")

        self.submit.side_effect = submitted
        self.run_validation()
        self.submit.assert_called_once_with(["notify", self.directory.name, "", "7"])

    def test_unconfigured_provider_runs_local_hook(self):
        self.validation.publishing_manager = MagicMock(configured=False)
        self.run_validation()
        self.submit.assert_called_once_with(["notify", self.directory.name, "", "7"])
        self.validation.publishing_manager.publish.assert_not_called()

    def test_scheduled_validation_runs_local_hook(self):
        self.validation.should_perform_intermediary_validation.return_value = True
        self.validation.run_validations(step=7)
        self.submit.assert_called_once_with(["notify", self.directory.name, "", "7"])

    def test_base_model_validation_runs_local_hook(self):
        self.validation.run_validations(step=0, validation_type="base_model")
        self.submit.assert_called_once_with(["notify", self.directory.name, "", "7"])

    def test_provider_hooks_keep_each_result_paths_without_extra_local_hook(self):
        self.validation.publishing_manager = MagicMock(configured=True)
        self.validation.publishing_manager.publish.return_value = [
            SimpleNamespace(uri="s3://bucket/run", artifact_path=self.directory.name),
            None,
            SimpleNamespace(uri="https://example.com/run", artifact_path=self.directory.name),
        ]
        self.run_validation()
        self.assertEqual(
            self.submit.call_args_list,
            [
                call(["notify", self.directory.name, "s3://bucket/run", "7"]),
                call(["notify", self.directory.name, "https://example.com/run", "7"]),
            ],
        )

    def test_provider_failure_does_not_run_local_hook(self):
        self.validation.publishing_manager = MagicMock(configured=True)
        self.validation.publishing_manager.publish.side_effect = RuntimeError("upload failed")
        self.run_validation()
        self.submit.assert_not_called()

    def test_provider_without_successful_results_does_not_run_hook(self):
        self.validation.publishing_manager = MagicMock(configured=True)
        self.validation.publishing_manager.publish.return_value = [None]
        self.run_validation()
        self.submit.assert_not_called()

    def test_skipped_validation_does_not_run_hook(self):
        self.run_validation(skip_execution=True)
        self.submit.assert_not_called()
        self.validation.process_prompts.assert_not_called()

    def test_missing_pipeline_does_not_run_hook(self):
        self.validation.model.pipeline = None
        self.run_validation()
        self.submit.assert_not_called()

    def test_generation_failure_or_abort_does_not_run_hook(self):
        for error in (RuntimeError("generation failed"), ValidationAbortedException("aborted")):
            with self.subTest(error=type(error).__name__):
                self.validation.process_prompts.side_effect = error
                with self.assertRaises(type(error)):
                    self.run_validation()
                self.submit.assert_not_called()

    def test_distributed_non_main_rank_does_not_run_hook(self):
        self.validation.accelerator.is_main_process = False
        self.validation._use_distributed_validation.return_value = True
        self.run_validation()
        self.validation.process_prompts.assert_called_once()
        self.submit.assert_not_called()

    def test_external_script_launch_does_not_run_hook(self):
        self.validation.config.validation_method = "external-script"
        self.validation._run_external_validation = MagicMock(return_value=True)
        self.run_validation()
        self.validation._run_external_validation.assert_called_once()
        self.submit.assert_not_called()

    def test_disabled_hook_does_not_submit(self):
        for template in (None, "", "None"):
            with self.subTest(template=template):
                self.validation.config.post_upload_script = template
                self.run_validation()
                self.submit.assert_not_called()
