import os
import tempfile
import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from simpletuner.helpers.models.common import AudioModelFoundation, ModelTypes, PipelineTypes, PredictionTypes
from simpletuner.helpers.training import validation_audio
from simpletuner.helpers.training.validation import Validation, ValidationPrompt, prepare_validation_prompt_list


class MockAudioModel(AudioModelFoundation):
    PREDICTION_TYPE = PredictionTypes.EPSILON
    MODEL_TYPE = ModelTypes.TRANSFORMER
    NAME = "MockAudioModel"
    DEFAULT_PIPELINE_TYPE = PipelineTypes.TEXT2AUDIO
    PIPELINE_CLASSES = {PipelineTypes.TEXT2AUDIO: MagicMock}
    VALIDATION_USES_NEGATIVE_PROMPT = False

    def __init__(self):
        config = MagicMock()
        config.model_family = "ace_step"
        config.pretrained_model_name_or_path = "dummy_path"
        config.twinflow_enabled = False  # audio mock uses epsilon prediction; disable TwinFlow guard
        super().__init__(config=config, accelerator=MagicMock())
        self.pipeline = MagicMock()
        self.controlnet = None
        self.vae = None
        self.text_encoders = None

    def setup_training_noise_schedule(self):
        self.noise_schedule = MagicMock()
        return self.config, self.noise_schedule
        self.NAME = "MockAudioModel"
        self.PIPELINE_CLASSES = {}
        self.DEFAULT_PIPELINE_TYPE = None
        self.VALIDATION_USES_NEGATIVE_PROMPT = False
        self.config = MagicMock()
        self.config.controlnet = False
        self.config.weight_dtype = torch.float32
        self.model = MagicMock()
        self.accelerator = MagicMock()
        self.accelerator.device = "cpu"
        self.controlnet = None
        self.vae = None
        self.text_encoders = None

    def requires_conditioning_validation_inputs(self):
        return False

    def validation_image_input_edge_length(self):
        return None

    def update_pipeline_call_kwargs(self, kwargs):
        self.last_pipeline_kwargs = dict(kwargs)
        return kwargs

    def convert_text_embed_for_pipeline(self, embed, prompt=None):
        return {}

    def _encode_prompts(self, prompts, is_validation=False, is_negative_prompt=False):
        return {}

    def convert_negative_text_embed_for_pipeline(self, prompt, text_embedding):
        return {}

    def model_predict(self, *args, **kwargs):
        return None

    def get_pipeline(self, **kwargs):
        return self.pipeline

    def move_models(self, device):
        pass


class TestAudioValidation(unittest.TestCase):
    def test_raw_validation_prompts_do_not_require_text_embed_cache(self):
        class NoTextCacheModel:
            def uses_text_embeddings_cache(self):
                return False

            def requires_conditioning_validation_inputs(self):
                return False

            def should_precompute_validation_negative_prompt(self):
                return False

        args = SimpleNamespace(
            model_family="heartmula",
            model_flavour="3b",
            controlnet=False,
            control=False,
            validation_using_datasets=False,
            validation_input=None,
            validation_prompt_library=False,
            user_prompt_library=None,
            validation_prompt="driving pop, bright synths",
            validation_negative_prompt="None",
            validation_disable_unconditional=True,
            data_backend_config="config/examples/_shared/heartmula-audio.json",
        )

        with patch("simpletuner.helpers.training.validation.StateTracker.get_args", return_value=args):
            metadata = prepare_validation_prompt_list(args, embed_cache=None, model=NoTextCacheModel())

        self.assertEqual([entry.prompt for entry in metadata["validation_prompts"]], [args.validation_prompt])
        self.assertEqual(metadata["validation_shortnames"], ["validation"])

    @patch("simpletuner.helpers.training.validation.StateTracker")
    @patch("simpletuner.helpers.training.validation.validation_audio.save_audio")
    @patch("simpletuner.helpers.training.validation.prepare_validation_prompt_list")
    @patch("simpletuner.helpers.training.validation._normalise_validation_sample")
    @patch("simpletuner.helpers.training.validation.Validation.setup_scheduler")
    @patch("simpletuner.helpers.training.validation.tqdm")
    def test_audio_validation_flow(
        self, mock_tqdm, mock_setup_scheduler, mock_normalise, mock_prepare_prompts, mock_save_audio, mock_state_tracker
    ):
        # Setup mocks
        mock_tqdm.side_effect = lambda x, **kwargs: x
        mock_setup_scheduler.return_value = None
        mock_normalise.return_value = ValidationPrompt(
            shortname="test",
            prompt="test prompt",
            lyrics="[verse]\nper prompt lyric",
        )
        mock_prepare_prompts.return_value = {
            "validation_prompts": ["test prompt"],
            "validation_shortnames": ["test"],
            "validation_sample_images": [],
        }
        mock_state_tracker.get_global_resume_step.return_value = 0
        mock_state_tracker.get_global_step.return_value = 1
        mock_state_tracker.get_epoch.return_value = 0
        mock_state_tracker.get_epoch_step.return_value = 0

        mock_accelerator = MagicMock()
        mock_accelerator.is_main_process = True
        mock_accelerator.device = torch.device("cpu")
        mock_accelerator.num_processes = 1

        mock_model = MockAudioModel()
        mock_model.pipeline = MagicMock()

        # Mock pipeline output
        mock_pipeline_result = MagicMock()
        mock_pipeline_result.audios = [torch.randn(1, 16000)]  # 1 sec audio
        del mock_pipeline_result.frames
        del mock_pipeline_result.images
        mock_model.pipeline.return_value = mock_pipeline_result

        mock_config = MagicMock(post_upload_script=None)
        mock_config.validation_num_inference_steps = 1
        mock_config.num_validation_images = 1
        mock_config.validation_guidance = 1.0
        mock_config.validation_guidance_real = 1.0
        mock_config.validation_no_cfg_until_timestep = None
        mock_config.model_family = "ace_step"
        mock_config.validation_randomize = False
        mock_config.use_ema = False
        mock_config.validation_adapter_mode = "none"
        mock_config.validation_adapter_path = None
        mock_config.validation_adapter_config = None
        mock_config.validation_adapter_name = None
        mock_config.validation_adapter_strength = 1.0
        mock_config.validation_noise_scheduler = "ddim"
        mock_config.validation_seed_source = "cpu"
        mock_config.validation_seed = 42
        mock_config.validation_lyrics = "[verse]\nglobal lyric"
        mock_config.weight_dtype = torch.float32
        mock_config.controlnet = False
        mock_config.control = False
        mock_config.should_abort.return_value = False
        mock_config.validation_resolution = 256
        mock_config.model_flavour = None
        mock_state_tracker.get_args.return_value = mock_config

        mock_embed_cache = MagicMock()
        mock_embed_cache.compute_embeddings_for_prompts.return_value = None

        # Instantiate Validation
        validation = Validation(
            accelerator=mock_accelerator,
            model=mock_model,
            distiller=None,
            args=mock_config,
            validation_prompt_metadata={
                "validation_prompts": ["test prompt"],
                "validation_shortnames": ["test"],
                "validation_sample_images": ["mock_sample"],
            },
            vae_path=None,
            weight_dtype=torch.float32,
            embed_cache=mock_embed_cache,
            ema_model=None,
        )

        # Run validation
        validation.global_resume_step = 0
        pipeline = mock_model.pipeline
        with patch.object(validation_audio.StateTracker, "get_webhook_handler") as webhook:
            validation.run_validations(step=1, validation_type="intermediary", force_evaluation=True)
            event = webhook.return_value.send_raw.call_args.kwargs["structured_data"]
            self.assertEqual(event["seed"], pipeline.call_args.kwargs["generator"].initial_seed())
            self.assertEqual(event["prompt"], "test prompt")

            mock_config.validation_randomize = True
            mock_model.pipeline = pipeline
            webhook.return_value.send_raw.reset_mock()
            validation.run_validations(step=2, validation_type="intermediary", force_evaluation=True)
            self.assertNotIn("generator", pipeline.call_args.kwargs)
            self.assertNotIn("seed", webhook.return_value.send_raw.call_args.kwargs["structured_data"])

        # Verify save_audio was called
        self.assertTrue(mock_save_audio.called)
        call_args = mock_save_audio.call_args
        self.assertIn("test", call_args[0][1])
        self.assertEqual(len(call_args[0][1]["test"]), 1)
        self.assertEqual(validation.validation_images, {"test": []})
        self.assertIn("test", validation.validation_audios)
        self.assertEqual(len(validation.validation_audios["test"]), 1)
        self.assertEqual(mock_model.last_pipeline_kwargs["lyrics"], "[verse]\nper prompt lyric")

    def test_audio_validation_prompt_library_provides_lyrics(self):
        class NoTextCacheModel:
            def uses_text_embeddings_cache(self):
                return False

            def requires_conditioning_validation_inputs(self):
                return False

            def should_precompute_validation_negative_prompt(self):
                return False

        args = SimpleNamespace(
            model_family="ace_step",
            model_flavour="v15-base",
            controlnet=False,
            control=False,
            validation_using_datasets=False,
            validation_input=None,
            validation_prompt_library="audio",
            user_prompt_library=None,
            validation_prompt=None,
            validation_negative_prompt="None",
            validation_disable_unconditional=True,
            data_backend_config="config/examples/_shared/acestep-audio.json",
        )

        with (
            patch("simpletuner.helpers.training.validation.StateTracker.get_args", return_value=args),
            patch("simpletuner.helpers.training.validation.StateTracker.get_validation_sample_images", return_value=[]),
        ):
            metadata = prepare_validation_prompt_list(args, embed_cache=None, model=NoTextCacheModel())

        entries = metadata["validation_prompts"]
        self.assertIn("audio_bright_synth_pop", metadata["validation_shortnames"])
        self.assertTrue(any(entry.lyrics and "\n" in entry.lyrics for entry in entries))

    @patch("simpletuner.helpers.training.validation_audio.StateTracker.get_webhook_handler", return_value=None)
    @patch("simpletuner.helpers.training.validation_audio.StateTracker.get_global_step", return_value=7)
    @patch("simpletuner.helpers.training.validation.StateTracker")
    @patch("simpletuner.helpers.training.validation.prepare_validation_prompt_list")
    @patch("simpletuner.helpers.training.validation._normalise_validation_sample")
    @patch("simpletuner.helpers.training.validation.Validation.setup_scheduler")
    @patch("simpletuner.helpers.training.validation.tqdm")
    def test_audio_validation_writes_wav_file(
        self,
        mock_tqdm,
        mock_setup_scheduler,
        mock_normalise,
        mock_prepare_prompts,
        mock_state_tracker,
        _mock_audio_step,
        _mock_audio_webhook,
    ):
        mock_tqdm.side_effect = lambda x, **kwargs: x
        mock_setup_scheduler.return_value = None
        mock_normalise.return_value = ValidationPrompt(shortname="test", prompt="test prompt")
        mock_prepare_prompts.return_value = {
            "validation_prompts": ["test prompt"],
            "validation_shortnames": ["test"],
            "validation_sample_images": [],
        }
        mock_state_tracker.get_global_resume_step.return_value = 0
        mock_state_tracker.get_global_step.return_value = 7
        mock_state_tracker.get_epoch.return_value = 0
        mock_state_tracker.get_epoch_step.return_value = 0
        mock_state_tracker.get_webhook_handler.return_value = None

        mock_accelerator = MagicMock()
        mock_accelerator.is_main_process = True
        mock_accelerator.device = torch.device("cpu")
        mock_accelerator.num_processes = 1
        mock_accelerator.trackers = []

        mock_model = MockAudioModel()
        mock_pipeline_result = SimpleNamespace(audios=[torch.zeros(1, 1600)])
        mock_model.pipeline.return_value = mock_pipeline_result

        with tempfile.TemporaryDirectory() as tmpdir:
            mock_config = MagicMock(post_upload_script=None)
            mock_config.output_dir = tmpdir
            mock_config.validation_num_inference_steps = 1
            mock_config.num_validation_images = 1
            mock_config.validation_guidance = 1.0
            mock_config.validation_guidance_real = 1.0
            mock_config.validation_no_cfg_until_timestep = None
            mock_config.model_family = "ace_step"
            mock_config.validation_randomize = False
            mock_config.use_ema = False
            mock_config.validation_adapter_mode = "none"
            mock_config.validation_adapter_path = None
            mock_config.validation_adapter_config = None
            mock_config.validation_adapter_name = None
            mock_config.validation_adapter_strength = 1.0
            mock_config.validation_noise_scheduler = "ddim"
            mock_config.validation_seed_source = "cpu"
            mock_config.validation_seed = 42
            mock_config.weight_dtype = torch.float32
            mock_config.controlnet = False
            mock_config.control = False
            mock_config.should_abort.return_value = False
            mock_config.validation_resolution = 256
            mock_config.model_flavour = None
            mock_state_tracker.get_args.return_value = mock_config

            validation = Validation(
                accelerator=mock_accelerator,
                model=mock_model,
                distiller=None,
                args=mock_config,
                validation_prompt_metadata={
                    "validation_prompts": ["test prompt"],
                    "validation_shortnames": ["test"],
                    "validation_sample_images": ["mock_sample"],
                },
                vae_path=None,
                weight_dtype=torch.float32,
                embed_cache=MagicMock(compute_embeddings_for_prompts=MagicMock(return_value=None)),
                ema_model=None,
            )

            validation.global_resume_step = 0
            validation.run_validations(step=7, validation_type="intermediary", force_evaluation=True)

            validation_dir = os.path.join(tmpdir, "validation_images")
            wav_files = [name for name in os.listdir(validation_dir) if name.endswith(".wav")]

        self.assertEqual(wav_files, ["step_7_test_0.wav"])

    def test_audio_extraction_prefers_audios_field(self):
        model = MockAudioModel()
        expected_audio = torch.randn(1, 16000)
        pipeline_result = SimpleNamespace(
            audios=[expected_audio],
            audio=object(),
        )

        extracted = model.extract_validation_audio(pipeline_result)

        self.assertEqual(len(extracted), 1)
        self.assertTrue(torch.equal(extracted[0], expected_audio))

    def test_numpy_audio_validation_payload_round_trips_as_tensor(self):
        audio = np.zeros((2, 1600), dtype=np.float32)

        serialised = Validation._serialise_media(audio)
        restored = Validation._deserialise_media(serialised)

        self.assertTrue(torch.is_tensor(restored))
        self.assertEqual(tuple(restored.shape), (2, 1600))
        self.assertEqual(restored.dtype, torch.float32)

    @patch("simpletuner.helpers.training.validation_audio._tensor_to_wav_buffer")
    @patch("simpletuner.helpers.training.validation_audio.StateTracker")
    def test_log_audio_to_webhook_sends_payloads(self, mock_state_tracker, mock_to_wav):
        audio_buffer = BytesIO(b"abc")
        audio_buffer.name = "sample.wav"
        mock_to_wav.return_value = audio_buffer
        webhook = MagicMock()
        mock_state_tracker.get_webhook_handler.return_value = webhook
        mock_state_tracker.get_job_id.return_value = "job-123"

        validation_audio.log_audio_to_webhook({"clip": [torch.zeros(1)]}, "clip", "prompt", sample_rate=22050)

        webhook.send.assert_called_once()
        send_kwargs = webhook.send.call_args.kwargs
        self.assertIn("audios", send_kwargs)
        self.assertEqual(send_kwargs["audios"][0], audio_buffer)

        webhook.send_raw.assert_called_once()
        raw_kwargs = webhook.send_raw.call_args.kwargs
        self.assertIn("audios", raw_kwargs)
        self.assertEqual(raw_kwargs["audios"][0]["mime_type"], "audio/wav")


if __name__ == "__main__":
    unittest.main()
