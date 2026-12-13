import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from simpletuner.helpers.models import disk_use_estimator as disk
from simpletuner.simpletuner_sdk.server.services.worker_disk import WorkerDiskEstimator


class ModelDiskUseTest(unittest.TestCase):
    def test_every_shipped_family_has_a_concrete_estimator(self):
        families = json.loads(Path(disk.__file__).with_name("model_metadata.json").read_text())
        for family, metadata in families.items():
            for flavour in [None, *metadata["flavour_choices"]]:
                with self.subTest(family=family, flavour=flavour):
                    estimator = disk.disk_use_estimator({"model_family": family, "model_flavour": flavour})
                    self.assertIsInstance(estimator, disk.DiskUseEstimator)
                    self.assertEqual(type(estimator).__module__, f"simpletuner.helpers.models.{family}.disk_use_estimator")
                    dataset = {"resolution": 512}
                    if isinstance(estimator, disk.AudioDiskUseEstimator):
                        dataset.update(dataset_type="audio", audio={"max_duration_seconds": 30})
                    elif estimator.temporal_stride:
                        dataset.update(dataset_type="video", video={"num_frames": 49})
                    self.assertGreaterEqual(estimator.latent_bytes(dataset), 0)
                    size = estimator.text_bytes(dataset)
                    self.assertGreaterEqual(size, 0)

    def test_registered_alias_uses_its_owning_package(self):
        from simpletuner.helpers.models.sd1x.model import StableDiffusion2

        with patch.dict(disk.ModelRegistry._registry, sd2x=StableDiffusion2):
            estimator = disk.disk_use_estimator({"model_family": "sd2x"})
            self.assertEqual(estimator.text_bytes({}), 77 * 1024 * 2)
        self.assertEqual(disk.disk_use_estimator({"model_family": "sd1x"}).text_bytes({}), 77 * 768 * 2)

    def test_cosmos3_reasoner_and_ace_step_variants(self):
        for flavour, layers, tensors in (("edge", 28, 3), ("nano", 36, 2), ("super-i2v", 64, 2)):
            estimator = disk.disk_use_estimator(
                {"model_family": "cosmos3", "model_flavour": flavour, "tokenizer_max_length": 256}
            )
            self.assertEqual(estimator.text_bytes({}), 256 * layers * tensors * 8 * 128 * 2)
        v15 = disk.disk_use_estimator({"model_family": "ace_step", "model_flavour": "v15-sft"})
        self.assertEqual(v15.latent_bytes({"audio": {"max_duration_seconds": 30}}), 30 * 25 * 64 * 2)
        self.assertEqual(v15.text_bytes({}), 256 * 1024 * 2)

    def test_unknown_family_does_not_import_user_supplied_path(self):
        with patch.object(disk, "import_module") as load:
            estimator = disk.disk_use_estimator({"model_family": "../other"})
            load.assert_not_called()
        self.assertIsNone(estimator.text_bytes({}))
        self.assertIsNone(estimator.latent_bytes({}))
        self.assertEqual(estimator.outputs(100, 10, [])["checkpoint_bytes"], 80)
        with self.assertRaises(TypeError):
            disk.DiskUseEstimator({})

    def test_hidream_stacked_encoders_and_full_precision(self):
        config = {"model_family": "hidream"}
        estimator = disk.disk_use_estimator(config)
        self.assertEqual(estimator.text_bytes({}), 34607104)
        self.assertEqual(estimator.latent_bytes({"resolution": 512}), 131072)
        config.update(mixed_precision="no", tokenizer_max_length=64, vae_dtype="fp32")
        estimator = disk.disk_use_estimator(config)
        self.assertEqual(estimator.text_bytes({}), (33 * 64 * 4096 + 2048) * 4)
        self.assertEqual(estimator.latent_bytes({"resolution": 512}), 262144)

    def test_flavours_and_first_video_frame(self):
        dataset = {"dataset_type": "video", "video": {"num_frames": 81}, "resolution": 512}
        wan = disk.disk_use_estimator({"model_family": "wan"})
        small = disk.disk_use_estimator({"model_family": "wan", "model_flavour": "ti2v-5b-2.2"})
        self.assertEqual(wan.latent_bytes(dataset), 21 * 64 * 64 * 16 * 2)
        self.assertEqual(small.latent_bytes(dataset), 21 * 32 * 32 * 48 * 2)
        self.assertIsNone(wan.latent_bytes({"dataset_type": "video", "resolution": 512}))
        self.assertEqual(wan.latent_bytes({"resolution": 512}), 64 * 64 * 16 * 2)
        self.assertEqual(
            disk.disk_use_estimator({"model_family": "flux", "model_flavour": "schnell"}).text_bytes({}),
            (256 * 4096 + 768) * 2,
        )

    def test_ideogram_projection(self):
        projected = disk.disk_use_estimator({"model_family": "ideogram", "model_flavour": "4.0"})
        current = disk.disk_use_estimator({"model_family": "ideogram"})
        self.assertEqual(projected.text_bytes({}), 2048 * 4608 * 2)
        self.assertEqual(current.text_bytes({}), 2048 * 13 * 4096 * 2)

    def test_minimax_lm_parameter_count_uses_the_trained_component(self):
        config = {
            "model_family": "minimaxmusic",
            "model_type": "lora",
            "lora_rank": 2,
            "minimax_music_train_component": "language_model",
        }
        estimator = disk.disk_use_estimator(config)
        model = SimpleNamespace(MODEL_SUBFOLDER="transformer", DEFAULT_LORA_TARGET=["to_k"], LM_LORA_TARGET=["k_proj"])
        self.assertEqual(estimator.model_subfolder(model), "language_model")
        self.assertEqual(
            estimator.trainable_parameters(model, [("block.k_proj.weight", [10, 20]), ("block.to_k.weight", [20, 20])]), 60
        )


class WorkerAudioCacheTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        songs = self.root / "songs"
        songs.mkdir()
        for i in range(2):
            (songs / f"{i}.wav").write_bytes(b"audio")
        self.dataset = {
            "id": "songs",
            "instance_data_dir": str(songs),
            "dataset_type": "audio",
            "audio": {"max_duration_seconds": 30},
            "caption_strategy": "instanceprompt",
            "instance_prompt": "music",
            "repeats": 10,
        }
        self.config = {"model_family": "minimaxmusic", "data_backend_config": [self.dataset], "max_train_steps": 100}

    def estimate(self, **settings):
        return WorkerDiskEstimator({**self.config, **settings}, self.root, self.root).estimate(
            model_gb=1, trainable_millions=1
        )

    def test_caption_dropout_adds_a_blank_for_every_clip_and_does_not_repeat_latents(self):
        result = self.estimate(caption_dropout_probability=0.01)
        self.assertFalse(result["cache_partial"])
        self.assertEqual(result["vae_cache_bytes"], 2 * 661504)
        self.assertEqual(result["text_cache_prompts"], 2)
        self.assertEqual(result["text_cache_extra"], 2)
        self.assertEqual(result["text_cache_bytes"], 4 * 49152000)
        self.assertEqual(result["text_cache_label"], "Audio conditioning cache")
        subtotal = result["model_bytes"] + result["output_peak_bytes"] + 2 * 98965504
        self.assertEqual(result["buffer_bytes"], (subtotal * 15 + 99) // 100)
        without = self.estimate(caption_dropout_probability=0)
        self.assertEqual(without["text_cache_bytes"], 2 * 49152000)
        self.assertEqual(without["vae_cache_bytes"], result["vae_cache_bytes"])

    def test_lm_uses_only_int64_rvq_codes(self):
        result = self.estimate(minimax_music_train_component="language_model", mixed_precision="no")
        self.assertFalse(result["cache_partial"])
        self.assertEqual(result["vae_cache_bytes"], 2 * 48000)
        self.assertEqual(result["vae_cache_label"], "RVQ audio code cache")
        self.assertEqual(result["text_cache_bytes"], 0)
        self.assertEqual(result["text_cache_extra"], 0)

    def test_edit_conditioning_is_per_file_but_dropout_can_be_shared(self):
        self.dataset.update(dataset_type="image", resolution=512)
        result = self.estimate(model_family="qwen_image", model_flavour="edit-v3", validation_disable_unconditional=True)
        self.assertEqual(result["text_cache_prompts"], 2)
        self.assertEqual(result["text_cache_extra"], 1)
        result = self.estimate(model_family="qwen_image", model_flavour="v2.0", validation_disable_unconditional=True)
        self.assertEqual(result["text_cache_prompts"], 1)
        self.assertEqual(result["text_cache_extra"], 1)

    def test_unknown_duration_and_disabled_storage(self):
        self.dataset.pop("audio")
        result = self.estimate()
        self.assertTrue(result["cache_partial"])
        self.assertIn("audio.max_duration_seconds", str(result["notes"]))
        self.dataset.update(image_embeds="remote", text_embeds="ram")
        self.config["data_backend_config"].extend(
            [
                {"id": "remote", "dataset_type": "image_embeds", "type": "aws"},
                {"id": "ram", "dataset_type": "text_embeds", "type": "memory"},
            ]
        )
        result = self.estimate()
        self.assertFalse(result["cache_partial"])
        self.assertEqual(result["vae_cache_bytes"] + result["text_cache_bytes"], 0)
