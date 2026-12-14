import os
import struct
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import ExifTags, Image, ImageOps

from simpletuner.helpers.data_backend.dataset_runtime import DatasetRuntime
from simpletuner.helpers.image_manipulation.batched_training_samples import BatchedTrainingSamples
from simpletuner.helpers.image_manipulation.training_sample import TrainingSample
from simpletuner.helpers.metadata.utils.duplicator import DatasetDuplicator
from simpletuner.helpers.training.state_tracker import StateTracker


class TestTrainingSample(unittest.TestCase):

    def setUp(self):
        self._state_tracker_original_args = StateTracker.get_args()
        self._state_tracker_original_attrs = {
            name: StateTracker.__dict__[name]
            for name in (
                "get_args",
                "get_data_backend_config",
                "get_resolution_by_aspect",
                "set_resolution_by_aspect",
                "_save_to_disk",
            )
        }

        # Create a simple image for testing
        self.image = Image.new("RGB", (1024, 768), "white")
        self.data_backend_id = "test_backend"
        self.image_metadata = {"original_size": (1024, 768)}

        # Assume StateTracker and other helpers are correctly set up to return meaningful values
        StateTracker.set_args(MagicMock(aspect_bucket_alignment=64, aspect_bucket_rounding=2))
        StateTracker.get_data_backend_config = MagicMock(
            return_value={
                "crop": True,
                "crop_style": "center",
                "crop_aspect": "square",
                "resolution": 512,
                "resolution_type": "pixel",
                "target_downsample_size": 768,
                "maximum_image_size": 1024,
                "aspect_bucket_alignment": 8,
            }
        )
        self.default_config = {
            "crop": False,
            "crop_style": "center",
            "crop_aspect": "square",
            "resolution": 512,
            "resolution_type": "pixel",
            "target_downsample_size": None,
            "maximum_image_size": None,
            "aspect_bucket_alignment": 64,
        }
        # Basic 1024×768 test image
        self.test_image = Image.new("RGB", (1024, 768), "white")
        self.test_metadata = {"original_size": (1024, 768)}
        # Make sure to isolate your test config from others
        self.original_get_data_backend_config = StateTracker.get_data_backend_config
        StateTracker.get_data_backend_config = lambda x: self.default_config

    def tearDown(self):
        for name, value in self._state_tracker_original_attrs.items():
            setattr(StateTracker, name, value)
        StateTracker.set_args(self._state_tracker_original_args)

    def test_batched_images_match_original_sample_preparation(self):
        pixels = np.random.default_rng(42).integers(0, 256, (150, 100, 3), dtype=np.uint8)
        metadata = {
            "original_size": (100, 150),
            "target_size": (64, 80),
            "intermediary_size": (64, 96),
            "crop_coordinates": (8, 0),
            "aspect_ratio": 0.8,
        }
        for crop_style in ("center", "random"):
            self.default_config["crop_style"] = crop_style
            for count in (1, 2):
                for as_array in (False, True):
                    with self.subTest(crop_style=crop_style, count=count, as_array=as_array):
                        grouped = {
                            "0.8": [
                                (f"{i}.png", pixels.copy() if as_array else Image.fromarray(pixels), metadata)
                                for i in range(count)
                            ]
                        }
                        results = BatchedTrainingSamples().process_aspect_grouped_images(grouped)
                        self.assertEqual(len(results), count)
                        for filepath, array, result_metadata in results:
                            # Fix the random offset so both paths select the same crop.
                            with patch("random.randint", return_value=3):
                                expected = TrainingSample(
                                    Image.fromarray(pixels), self.data_backend_id, dict(metadata), image_path=filepath
                                ).prepare()
                                actual = TrainingSample(
                                    Image.fromarray(array), self.data_backend_id, result_metadata, image_path=filepath
                                ).prepare()
                            np.testing.assert_array_equal(np.asarray(actual.image), np.asarray(expected.image))
                            self.assertEqual(actual.crop_coordinates, expected.crop_coordinates)
                            self.assertEqual(actual.aspect_ratio, expected.aspect_ratio)
                            self.assertEqual(result_metadata, metadata)

    def test_prepared_crop_uses_published_offsets_after_json_roundtrip(self):
        pixels = np.random.default_rng(13).integers(0, 256, (96, 128, 3), dtype=np.uint8)
        metadata = {
            "original_size": [128, 96],
            "intermediary_size": [128, 96],
            "target_size": [64, 64],
            "crop_coordinates": [11, 27],
            "aspect_ratio": 1.0,
            "prepared_geometry": True,
        }
        self.default_config.update(crop=True, crop_style="random")
        for image in (Image.fromarray(pixels), np.stack([pixels, pixels])):
            with self.subTest(payload=type(image)):
                sample = TrainingSample(image, self.data_backend_id, dict(metadata), image_path="sample.png")
                with patch.object(sample.cropper, "crop", side_effect=AssertionError("selected a new crop")):
                    prepared = sample.prepare()
                expected = np.asarray(image)[..., 11:75, 27:91, :]
                np.testing.assert_array_equal(np.asarray(prepared.image), expected)
                self.assertEqual(prepared.crop_coordinates, (11, 27))

    def test_orientation_with_malformed_gps_latitude(self):
        pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        for orientation in range(2, 9):
            with self.subTest(orientation=orientation):
                image = Image.fromarray(pixels)
                valid = Image.Exif()
                valid[ExifTags.Base.Orientation] = orientation
                image.info["exif"] = valid.tobytes()
                expected = ImageOps.exif_transpose(image)

                # Little-endian TIFF with a GPS subdirectory storing latitude as ASCII instead of rationals.
                image.info["exif"] = b"Exif\x00\x00" + b"".join(
                    (
                        struct.pack("<2sHIH", b"II", 42, 8, 2),
                        struct.pack("<HHIHH", ExifTags.Base.Orientation, 3, 1, orientation, 0),
                        struct.pack("<HHIII", ExifTags.IFD.GPSInfo, 4, 1, 38, 0),
                        struct.pack("<HHHI4sI", 1, ExifTags.GPS.GPSLatitude, 2, 4, b"abc\x00", 0),
                    )
                )
                sample = TrainingSample(image, self.data_backend_id, {"original_size": image.size})
                np.testing.assert_array_equal(np.asarray(sample.image), np.asarray(expected))
                self.assertNotIn(ExifTags.Base.Orientation, sample.image.getexif())

    def test_truncated_exif_header_keeps_decoded_pixels(self):
        pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        for raw in (b"Exif\x00\x00II*\x00", b"Exif\x00\x00BAD!"):
            with self.subTest(raw=raw):
                image = Image.fromarray(pixels)
                image.info["exif"] = raw
                sample = TrainingSample(image, self.data_backend_id, {"original_size": image.size})
                np.testing.assert_array_equal(np.asarray(sample.image), pixels)
                self.assertNotIn("exif", sample.image.info)

    def test_ascii_gps_version_preserves_orientation(self):
        pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        image = Image.fromarray(pixels)
        image.info["exif"] = b"Exif\x00\x00" + b"".join(
            (
                struct.pack("<2sHIH", b"II", 42, 8, 2),
                struct.pack("<HHIHH", 274, 3, 1, 6, 0),
                struct.pack("<HHIII", 34853, 4, 1, 38, 0),
                struct.pack("<HHHIII", 1, 0, 2, 7, 56, 0),
                b"abcdef\x00",
            )
        )
        sample = TrainingSample(image, self.data_backend_id, {"original_size": image.size})
        np.testing.assert_array_equal(np.asarray(sample.image), np.rot90(pixels, k=-1))
        self.assertNotIn(ExifTags.Base.Orientation, sample.image.getexif())

    def test_image_initialization(self):
        """Test that the image is correctly initialized and converted."""
        sample = TrainingSample(self.image, self.data_backend_id, self.image_metadata)
        self.assertEqual(sample.original_size, (1024, 768))

    def test_resize_reuses_the_prepared_alignment_crop_with_cropping_disabled(self):
        pixels = np.arange(128 * 96 * 3, dtype=np.uint8).reshape(96, 128, 3)
        metadata = {
            "original_size": [128, 96],
            "intermediary_size": [128, 96],
            "target_size": [64, 64],
            "crop_coordinates": [11, 27],
            "aspect_ratio": 1.0,
            "prepared_geometry": True,
        }
        self.default_config.update(crop=False, crop_style=None)
        sample = TrainingSample(Image.fromarray(pixels), self.data_backend_id, metadata, image_path="sample.png")
        with patch.object(sample.cropper, "crop", side_effect=AssertionError("selected a new crop")):
            prepared = sample.prepare()
        np.testing.assert_array_equal(np.asarray(prepared.image), pixels[11:75, 27:91, :])
        self.assertEqual(prepared.crop_coordinates, (11, 27))

    def _bind_pair(self, source, source_root, conditioning_root):
        datasets = {
            "source": DatasetRuntime("source", source, None, {"instance_data_dir": source_root}),
            "conditioning": DatasetRuntime("conditioning", None, None, {"instance_data_dir": conditioning_root}),
        }
        self.enterContext(patch.object(StateTracker, "datasets", datasets))

    def test_multiple_s3_prefixes_preserve_pairing_keys(self):
        from simpletuner.helpers.data_backend.base import conditioning_file_path
        from simpletuner.helpers.utils.pathing import normalize_data_path

        roots = ["train/", "other/"]
        source = MagicMock()
        source.get_abs_path.side_effect = lambda key: key
        self._bind_pair(source, roots, roots)
        path = "other/day/photo.png"
        pairing_key = normalize_data_path(path, roots)
        self.assertEqual(conditioning_file_path(pairing_key, roots, {}), path)
        sample = TrainingSample(self.image, "conditioning", self.image_metadata, image_path=path)
        self.assertEqual(sample.training_sample_path("source"), path)

    def test_training_sample_path_preserves_relative_source_key_for_empty_source_root(self):
        class SourceBackend:
            def get_abs_path(self, sample_path):
                return sample_path if sample_path == "17.jpg" else None

        source_backend_id = "source"
        conditioning_backend_id = "conditioning"
        conditioning_root = "/tmp/simpletuner-conditioning"
        self._bind_pair(SourceBackend(), "", conditioning_root)

        sample = TrainingSample(
            self.image,
            conditioning_backend_id,
            self.image_metadata,
            image_path=f"{conditioning_root}/17.jpg",
        )

        self.assertEqual(sample.training_sample_path(source_backend_id), "17.jpg")

    def test_training_sample_path_uses_explicit_pairing_metadata(self):
        class SourceBackend:
            def get_abs_path(self, sample_path):
                return sample_path if sample_path == "17.mp4" else None

        source_backend_id = "source"
        conditioning_backend_id = "conditioning"
        self._bind_pair(SourceBackend(), "", "/tmp/simpletuner-conditioning")

        sample = TrainingSample(
            self.image,
            conditioning_backend_id,
            {**self.image_metadata, "training_sample_path": "17.mp4"},
            image_path="/tmp/simpletuner-conditioning/17.png",
        )

        self.assertEqual(sample.training_sample_path(source_backend_id), "17.mp4")

    def test_training_sample_path_resolves_relative_pairing_inside_source_root(self):
        class SourceBackend:
            def get_abs_path(self, sample_path):
                return os.path.abspath(sample_path)

        source_backend_id = "source"
        conditioning_backend_id = "conditioning"
        with tempfile.TemporaryDirectory() as tmpdir:
            source_root = os.path.join(tmpdir, "source")
            conditioning_root = os.path.join(tmpdir, "conditioning")
            self._bind_pair(SourceBackend(), source_root, conditioning_root)

            sample = TrainingSample(
                self.image,
                conditioning_backend_id,
                {**self.image_metadata, "training_sample_path": "17.mp4"},
                image_path=os.path.join(conditioning_root, "17.png"),
            )

            self.assertEqual(sample.training_sample_path(source_backend_id), os.path.join(source_root, "17.mp4"))

    def test_training_sample_path_resolves_relative_conditioning_path_inside_source_root(self):
        class SourceBackend:
            def get_abs_path(self, sample_path):
                return os.path.abspath(sample_path)

        source_backend_id = "source"
        conditioning_backend_id = "conditioning"
        with tempfile.TemporaryDirectory() as tmpdir:
            source_root = os.path.join(tmpdir, "source")
            conditioning_root = os.path.join(tmpdir, "conditioning")
            self._bind_pair(SourceBackend(), source_root, conditioning_root)

            sample = TrainingSample(
                self.image,
                conditioning_backend_id,
                self.image_metadata,
                image_path="17.png",
            )

            self.assertEqual(sample.training_sample_path(source_backend_id), os.path.join(source_root, "17.png"))

    def test_training_sample_path_does_not_remap_absolute_sibling_conditioning_root(self):
        source_backend_id = "source"
        conditioning_backend_id = "conditioning"
        with tempfile.TemporaryDirectory() as tmpdir:
            source_root = os.path.join(tmpdir, "source")
            conditioning_root = os.path.join(tmpdir, "conditioning")
            sibling_path = os.path.join(tmpdir, "conditioning-other", "17.png")
            self._bind_pair(MagicMock(get_abs_path=os.path.abspath), source_root, conditioning_root)

            sample = TrainingSample(
                self.image,
                conditioning_backend_id,
                self.image_metadata,
                image_path=sibling_path,
            )

            self.assertEqual(sample.training_sample_path(source_backend_id), sibling_path)

    def test_training_sample_path_preserves_relative_sibling_conditioning_directory(self):
        source_backend_id = "source"
        conditioning_backend_id = "conditioning"
        with tempfile.TemporaryDirectory() as tmpdir:
            source_root = os.path.join(tmpdir, "source")
            self._bind_pair(MagicMock(get_abs_path=os.path.abspath), source_root, "conditioning")

            sample = TrainingSample(
                self.image,
                conditioning_backend_id,
                self.image_metadata,
                image_path=os.path.join("conditioning-other", "17.png"),
            )

            self.assertEqual(
                sample.training_sample_path(source_backend_id),
                os.path.join(source_root, "conditioning-other", "17.png"),
            )

    def test_i2v_first_frame_metadata_copy_targets_png_and_preserves_pairing_path(self):
        from simpletuner.helpers.metadata.backends.base import MetadataBackend

        class FakeMetadata:
            bind_preparation_source = MetadataBackend.bind_preparation_source

            def __init__(self):
                self.aspect_ratio_bucket_indices = {"1.0": ["25.mp4"]}
                self.image_metadata = {"25.mp4": {"original_size": (480, 270), "aspect_ratio": 1.83}}
                self.config = {}
                self.cache_saved = False

            def reload_cache(self, set_config=False):
                return None

            def set_readonly(self):
                self.read_only = True

            def save_image_metadata(self):
                return None

            def save_cache(self):
                self.cache_saved = True

            def print_debug_info(self):
                return None

        source_meta = FakeMetadata()
        target_meta = FakeMetadata()
        target_meta.aspect_ratio_bucket_indices = {}
        target_meta.image_metadata = {}
        with tempfile.TemporaryDirectory() as tmpdir:
            source_meta.instance_data_dir = ""
            target_meta.instance_data_dir = tmpdir
            source = DatasetRuntime("source", None, source_meta, {"resolution": 480, "resolution_type": "pixel_area"})
            target = DatasetRuntime(
                "conditioning",
                None,
                target_meta,
                {
                    "dataset_type": "conditioning",
                    "conditioning_type": "reference_strict",
                    "conditioning_config": {"type": "i2v_first_frame"},
                },
            )
            with patch.object(StateTracker, "set_data_backend_config", side_effect=AssertionError("global dataset write")):
                DatasetDuplicator.copy_metadata(source, target)

            expected_path = os.path.join(tmpdir, "25.png")
            self.assertEqual(target_meta.aspect_ratio_bucket_indices["1.0"], [expected_path])
            self.assertIn(expected_path, target_meta.image_metadata)
            self.assertEqual(target_meta.image_metadata[expected_path]["training_sample_path"], "25.mp4")
            self.assertEqual(target_meta.image_metadata[expected_path]["image_path"], expected_path)
            self.assertTrue(target_meta.cache_saved)

    def test_conditioning_path_translation_does_not_escape_target_for_external_absolute_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = os.path.join(tmpdir, "source")
            target_dir = os.path.join(tmpdir, "target")
            inside_path = os.path.join(source_dir, "nested", "clip.mp4")
            outside_path = os.path.join(tmpdir, "outside", "clip.mp4")
            relative_path = os.path.join("relative", "clip.mp4")

            translated_inside = DatasetDuplicator._translate_conditioning_path(
                inside_path,
                source_dir,
                target_dir,
                "i2v_first_frame",
            )
            translated_outside = DatasetDuplicator._translate_conditioning_path(
                outside_path,
                source_dir,
                target_dir,
                "i2v_first_frame",
            )
            translated_relative = DatasetDuplicator._translate_conditioning_path(
                relative_path,
                source_dir,
                target_dir,
                "i2v_first_frame",
            )

        self.assertEqual(translated_inside, os.path.join(target_dir, "nested", "clip.png"))
        self.assertEqual(translated_outside, os.path.join(target_dir, "clip.png"))
        self.assertEqual(translated_relative, os.path.join(target_dir, "clip.png"))
        self.assertEqual(os.path.commonpath([target_dir, translated_outside]), target_dir)

    def test_conditioning_path_translation_handles_commonpath_root_mismatch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            source_dir = os.path.join(tmpdir, "source")
            target_dir = os.path.join(tmpdir, "target")
            external_path = os.path.join(tmpdir, "outside", "clip.mp4")

            with patch("simpletuner.helpers.metadata.utils.duplicator.os.path.commonpath", side_effect=ValueError):
                translated = DatasetDuplicator._translate_conditioning_path(
                    external_path,
                    source_dir,
                    target_dir,
                    "i2v_first_frame",
                )

        self.assertEqual(translated, os.path.join(target_dir, "clip.png"))

    def test_image_downsample(self):
        """Test that downsampling is correctly applied before cropping."""
        sample = TrainingSample(self.image, self.data_backend_id, self.image_metadata)
        self.assertEqual(sample.current_size, (1024, 768), "Size was not correct before prepare.")
        sample.prepare()
        self.assertEqual(
            sample.image.size,
            sample.current_size,
            f"Sample current_size was not updated? {sample.__dict__}",
        )
        self.assertEqual(
            sample.image.size,
            sample.target_size,
            f"Sample target size did not get reached by the image size. {sample.__dict__}",
        )

    def test_no_crop(self):
        """Test handling when cropping is disabled."""
        StateTracker.get_data_backend_config = lambda x: {
            "crop": False,
            "crop_style": "random",
            "resolution": 512,
            "resolution_type": "pixel",
        }
        sample = TrainingSample(self.image, self.data_backend_id, self.image_metadata)
        original_size = sample.image.size
        sample.prepare()
        self.assertNotEqual(sample.image.size, original_size)  # Ensure resizing occurs

    def test_intermediary_image_resize_uses_direct_trainingsample_call(self):
        sample = TrainingSample(Image.new("RGB", (64, 64), "white"), self.data_backend_id, {"original_size": (64, 64)})
        sample.valid_metadata = True
        sample.target_size = (32, 32)
        sample.intermediary_size = (48, 32)
        sample.target_aspect_ratio = 1.0
        sample.batch_processor.batch_resize_images = MagicMock()

        resized_array = np.zeros((32, 48, 3), dtype=np.uint8)
        cropper = MagicMock()
        cropper.crop.side_effect = lambda _width, _height: (sample.image, (0, 0))
        sample.cropper = cropper

        with patch(
            "simpletuner.helpers.image_manipulation.training_sample.tsr.batch_resize_images",
            return_value=[resized_array],
        ) as resize_images:
            sample.resize()

        resize_images.assert_called_once()
        image_args, size_args = resize_images.call_args.args
        self.assertEqual(len(image_args), 1)
        self.assertEqual(image_args[0].shape, (64, 64, 3))
        self.assertEqual(size_args, [(48, 32)])
        sample.batch_processor.batch_resize_images.assert_not_called()
        self.assertEqual(sample.image.size, (48, 32))

    def test_crop_coordinates(self):
        """Test that cropping returns correct coordinates."""
        sample = TrainingSample(self.image, self.data_backend_id, self.image_metadata)
        sample.prepare()
        self.assertIsNotNone(sample.crop_coordinates)  # Crop coordinates should be set

    def test_aspect_ratio_square_up(self):
        """Test that the aspect ratio is preserved after processing."""
        sample = TrainingSample(self.image, self.data_backend_id, self.image_metadata)
        original_aspect = round(sample.original_size[0] / sample.original_size[1], 2)
        sample.prepare()
        processed_aspect = round(sample.image.size[0] / sample.image.size[1], 2)
        self.assertEqual(processed_aspect, 1.38)  # when 64px divisible, we're at 1.38 now.

    def test_return_tensor(self):
        """Test tensor conversion if requested."""
        sample = TrainingSample(self.image, self.data_backend_id, self.image_metadata)
        prepared_sample = sample.prepare(return_tensor=True)
        # Check if returned object is a tensor (mock or check type if actual tensor transformation is applied)
        self.assertTrue(isinstance(prepared_sample.aspect_ratio, float))  # Placeholder check

    # -----------------------
    # New Tests for Video Data
    # -----------------------

    def test_video_initialization_4d(self):
        """
        Test that a 4D NumPy array (frames, height, width, channels)
        is recognized and processed similarly to images.
        """
        # Create a dummy "video" with shape [frames, H, W, C] = [10, 720, 1280, 3]
        video_data = np.zeros((10, 720, 1280, 3), dtype=np.uint8)
        video_metadata = {"original_size": (1280, 720)}

        sample = TrainingSample(
            video_data,
            self.data_backend_id,
            video_metadata,
            model=MagicMock(MAXIMUM_CANVAS_SIZE=None, get_transforms=MagicMock()),
        )
        self.assertEqual(sample.original_size, (1280, 720))
        # Confirm it doesn't crash
        sample.prepare()
        # After crop to square=512, we might see shape [frames, 512, 512, 3] or smaller
        self.assertTrue(isinstance(sample.image, np.ndarray))
        self.assertTrue(sample.image.shape[-1] == 3)  # last dim still color channels

    def test_video_initialization_5d_fails(self):
        """
        Test that a 5D NumPy array (batch, frames, channels, height, width)
        fails since it is invalid.
        """
        # Create a dummy "video" with shape [B, F, C, H, W] = [2, 10, 3, 720, 1280]
        video_data = np.zeros((2, 10, 3, 720, 1280), dtype=np.uint8)
        video_metadata = {"original_size": (1280, 720)}

        with self.assertRaises(ValueError):
            TrainingSample(video_data, self.data_backend_id, video_metadata)

    def test_video_square_crop(self):
        """
        Test that a 'square' aspect ratio truly yields a square shape for 4D video data.
        """
        # Create dummy video: [frames=5, H=600, W=800, C=3]
        video_data = np.zeros((5, 1024, 1024, 3), dtype=np.uint8)
        video_metadata = {"original_size": (1024, 1024)}

        sample = TrainingSample(
            video_data,
            self.data_backend_id,
            video_metadata,
            model=MagicMock(
                MAXIMUM_CANVAS_SIZE=None,
                get_transforms=MagicMock(return_value=MagicMock()),
            ),
        )
        sample.prepare()
        # The shape should reflect a final square dimension <= 512
        final_shape = sample.image.shape
        # E.g. [5, newH, newW, 3]
        self.assertEqual(final_shape[-1], 3)
        self.assertEqual(final_shape[1], final_shape[2], "Video should be square in H/W")

    def test_video_random_crop(self):
        """
        Test that random cropping works for 4D video data.
        """
        # Overwrite config to use random cropping
        StateTracker.get_data_backend_config = MagicMock(
            return_value={
                "crop": True,
                "crop_style": "random",
                "crop_aspect": "square",
                "resolution": 256,  # smaller for quick test
                "resolution_type": "pixel",
            }
        )
        # shape [frames=3, H=300, W=400, C=3]
        video_data = np.ones((3, 300, 400, 3), dtype=np.uint8)
        video_metadata = {"original_size": (400, 300)}

        sample = TrainingSample(
            video_data,
            self.data_backend_id,
            video_metadata,
            model=MagicMock(MAXIMUM_CANVAS_SIZE=None, get_transforms=MagicMock()),
        )
        sample.prepare()

        # The final shape should be [3, 256, 256, 3] or smaller
        self.assertEqual(sample.image.shape[0], 3)
        self.assertEqual(sample.image.shape[-1], 3)
        self.assertTrue(sample.image.shape[1] == sample.image.shape[2])

    def test_video_no_crop(self):
        """
        Ensure that when crop=False, a video is simply resized or left alone,
        but does not do a random or center crop.
        """
        # Overwrite config to disable cropping
        StateTracker.get_data_backend_config = MagicMock(
            return_value={
                "crop": False,
                "crop_style": "center",
                "resolution": 128,
                "resolution_type": "pixel",
            }
        )
        video_data = np.zeros((4, 240, 320, 3), dtype=np.uint8)
        video_metadata = {"original_size": (320, 240)}

        sample = TrainingSample(
            video_data,
            self.data_backend_id,
            video_metadata,
            model=MagicMock(MAXIMUM_CANVAS_SIZE=None, get_transforms=MagicMock()),
        )
        sample.prepare()
        # Without crop, the pipeline might just do a direct resize to e.g. 128 px on the shorter edge
        final_shape = sample.image.shape
        self.assertEqual(final_shape[0], 4)  # frames unchanged
        self.assertTrue(final_shape[1] <= 128 or final_shape[2] <= 128)
        # or whatever your code does if it sees crop=False

    def test_no_crop_preserves_aspect_ratio_if_not_forced(self):
        """
        If `crop=False` and we do not forcibly set `crop_aspect='square'` in the code,
        the result should keep the original aspect ratio or a uniform scale.
        """
        self.default_config["crop"] = False
        # To avoid forcing squares, let's not set 'crop_aspect' to 'square'
        self.default_config["crop_aspect"] = "preserve"  # or something that your code interprets as no forced square
        self.default_config["resolution"] = 256

        sample = TrainingSample(
            self.test_image,
            data_backend_id=self.data_backend_id,
            image_metadata=self.test_metadata,
        )
        sample.prepare()

        final_w, final_h = sample.image.size
        final_aspect = sample.aspect_ratio
        original_aspect = round(1024 / 768, 3)
        self.assertNotEqual(
            final_aspect,
            original_aspect,
        )
        self.assertNotEqual(
            final_aspect,
            1.0,
        )

        # Confirm we did scale down to 256 or smaller on at least one dimension
        self.assertTrue(
            final_w <= 256 or final_h <= 256,
            f"Expected at least one dimension to be ≤ 256, but got ({final_w}, {final_h})",
        )

    def test_no_crop_forced_square_is_skipped(self):
        """
        Even if 'crop_aspect' is set to 'square', if crop=False, we expect the code
        to skip any forced square logic and preserve aspect ratio.
        """
        self.default_config["crop"] = False
        self.default_config["crop_aspect"] = "square"
        self.default_config["resolution"] = 512

        sample = TrainingSample(
            self.test_image,
            data_backend_id=self.data_backend_id,
            image_metadata=self.test_metadata,
        )
        sample.prepare()

        final_w, final_h = sample.image.size
        self.assertNotEqual(
            final_w,
            final_h,
            "No-crop scenario should not force a square shape if we truly skip crop logic.",
        )

    def test_no_crop_64px_alignment(self):
        """
        If we want to enforce that final dimensions are multiples of 64,
        test that the code does so without squishing.
        """
        # Suppose we have logic that snaps to multiples of 64.
        self.default_config["crop"] = False
        self.default_config["resolution"] = 999  # something that won't be a multiple of 64
        # We'll pretend there's some internal code that rounds final sizes to multiples of 64.

        sample = TrainingSample(
            self.test_image,
            data_backend_id=self.data_backend_id,
            image_metadata=self.test_metadata,
        )
        sample.prepare()
        final_w, final_h = sample.image.size

        # Check the code hasn't forced a square
        self.assertNotEqual(
            final_w,
            final_h,
            "64px alignment should preserve aspect ratio unless the original was square.",
        )

        # Check multiples of 64
        self.assertEqual(final_w % 64, 0, f"Expected width to be multiple of 64, got {final_w}")
        self.assertTrue(
            final_h % 64
            in [
                0,
                64,
            ],  # or 0, if your code also strictly enforces height to multiple of 64
            f"Expected height to be multiple of 64, got {final_h}",
        )

    def test_no_crop_video_preserves_frames_and_aspect(self):
        """
        For a video in 4D shape, ensure that no-crop scenario
        preserves original ratio (or a uniform scale) and the same frame count.
        """
        self.default_config["crop"] = False
        self.default_config["resolution"] = 400
        # Dummy video: shape [frames=5, H=600, W=1200, C=3] => aspect ~2.0
        video_data = np.zeros((5, 600, 1200, 3), dtype=np.uint8)
        video_metadata = {"original_size": (1200, 600)}

        sample = TrainingSample(
            video_data,
            self.data_backend_id,
            video_metadata,
            model=MagicMock(MAXIMUM_CANVAS_SIZE=None, get_transforms=MagicMock()),
        )
        sample.prepare()
        final_frames, final_h, final_w, final_c = sample.image.shape

        self.assertEqual(final_frames, 5, "Should preserve frame count in no-crop scenario.")
        self.assertEqual(final_c, 3, "Color channels should remain 3.")
        final_aspect = round(final_w / final_h, 2)
        self.assertAlmostEqual(
            final_aspect,
            2.0,
            places=1,
            msg=f"Should preserve ~2:1 ratio: {sample.__dict__}",
        )
        # Also confirm we scaled down
        self.assertTrue(
            final_w <= 400 or final_h <= 400,
            f"Expected at least one dimension to be ≤ 400, got {final_w}x{final_h}",
        )

    def test_no_crop_too_big_image_downscale_only(self):
        """
        If the original image is bigger than 'resolution', we only downscale,
        no cropping, preserving aspect.
        """
        self.default_config["crop"] = False
        self.default_config["resolution"] = 256
        # 2000×1500 => aspect ~1.333
        huge_img = Image.new("RGB", (2000, 1500), "white")
        sample = TrainingSample(huge_img, self.data_backend_id, {"original_size": (2000, 1500)})
        sample.prepare()

        final_w, final_h = sample.image.size
        self.assertTrue(
            final_w <= 256 or final_h <= 256,
            f"Should be scaled down near 256 max, got {final_w}x{final_h}",
        )
        # Check aspect ratio
        expected_ratio = round(final_w / final_h, 2)
        actual_ratio = sample.aspect_ratio
        self.assertEqual(
            expected_ratio,
            actual_ratio,
            f"Aspect ratio must be preserved for no-crop: {sample.__dict__}",
        )
        self.assertNotEqual(sample.aspect_ratio, 1.0, "Should not force a square shape in this case.")

    def test_no_crop_small_image_upscale_only_if_configured(self):
        """
        If the original image is smaller than resolution, decide if we actually upscale
        or leave it alone (depending on your logic). We can test either outcome.
        """
        self.default_config["crop"] = False
        self.default_config["resolution"] = 512
        # 128×96 => aspect ~1.333
        small_img = Image.new("RGB", (128, 96), "white")
        sample = TrainingSample(small_img, self.data_backend_id, {"original_size": (128, 96)})
        sample.prepare()

        final_w, final_h = sample.image.size
        # If your code does not upscale, we'd expect still 128×96.
        # If your code upscales to 512 on one side, we'd expect e.g. 512×384.
        # Let's assume we allow upscaling to 512.
        self.assertTrue(
            final_w >= 128 and final_h >= 96,
            "Should have upscaled the small image in no-crop mode.",
        )
        # Check ratio is still ~1.333
        expected_ratio = round(final_w / final_h, 2)
        actual_ratio = sample.aspect_ratio
        self.assertEqual(
            expected_ratio,
            actual_ratio,
            f"Aspect ratio must be preserved for no-crop upscaling.",
        )
        self.assertNotEqual(sample.aspect_ratio, 1.0, "Should not force a square shape in this case.")

    def test_image_square_crop_preserves_square_input(self):
        """Test that square cropping works correctly."""
        square_img = Image.new("RGB", (1024, 1024), "white")
        sample = TrainingSample(square_img, self.data_backend_id, {"original_size": (1024, 1024)})

        sample.prepare()
        # The image should be cropped to a square shape
        self.assertEqual(sample.image.size[0], sample.image.size[1])
        self.assertEqual(sample.image.size[0], 512)
        self.assertEqual(sample.aspect_ratio, 1.0)

    def test_image_square_crop_from_random_aspect_ratio(self):
        """Test that square cropping works correctly."""
        random_img = Image.new("RGB", (800, 600), "white")
        # enable square cropping
        StateTracker.get_data_backend_config = MagicMock(
            return_value={
                "crop": True,
                "crop_style": "center",
                "crop_aspect": "square",
                "resolution": 512,
                "resolution_type": "pixel",
            }
        )
        sample = TrainingSample(random_img, self.data_backend_id, {"original_size": (800, 600)})

        sample.prepare()
        # The image should be cropped to a square shape
        self.assertEqual(sample.aspect_ratio, 1.0, f"Bad sample: {sample.__dict__}")
        self.assertEqual(sample.image.size[0], sample.image.size[1])
        self.assertEqual(sample.image.size[0], 512)

    def test_area_resolution_square_crop_exact_aspect_ratio(self):
        """
        Test that when using area-based resolution (1.048576) with square crop,
        we get exactly 1024x1024 images with aspect ratio 1.0, not 1056x1056.
        """
        # Mock StateTracker methods to prevent file operations
        StateTracker.get_args = MagicMock(
            return_value=MagicMock(aspect_bucket_alignment=64, aspect_bucket_rounding=2, output_dir="/tmp")
        )
        StateTracker.set_resolution_by_aspect = MagicMock()
        StateTracker.get_resolution_by_aspect = MagicMock(return_value=None)
        StateTracker._save_to_disk = MagicMock()

        # Configure for area-based resolution with square crop
        StateTracker.get_data_backend_config = MagicMock(
            return_value={
                "crop": True,
                "crop_style": "random",
                "crop_aspect": "square",
                "resolution": 1.048576,  # This should map to 1024x1024
                "resolution_type": "area",
                "target_downsample_size": 1.048576,
                "maximum_image_size": 1.048576,
            }
        )

        # Test with various input sizes
        test_cases = [
            (1920, 1080),  # 16:9
            (3883, 5825),  # Portrait
            (5787, 3858),  # Landscape
            (1024, 1024),  # Already square
            (800, 600),  # 4:3
        ]

        for width, height in test_cases:
            with self.subTest(input_size=(width, height)):
                test_img = Image.new("RGB", (width, height), "white")
                sample = TrainingSample(
                    test_img,
                    self.data_backend_id,
                    {"original_size": (width, height)},
                    model=MagicMock(
                        MAXIMUM_CANVAS_SIZE=None,
                        get_transforms=MagicMock(return_value=lambda x: x),
                    ),
                )

                prepared = sample.prepare()

                # Check that the target size is exactly 1024x1024
                self.assertEqual(
                    sample.target_size,
                    (1024, 1024),
                    f"Target size should be 1024x1024, not {sample.target_size}",
                )

                # Check that the final image is exactly 1024x1024
                self.assertEqual(
                    sample.image.size,
                    (1024, 1024),
                    f"Image size should be 1024x1024, not {sample.image.size}",
                )

                # Check that aspect ratio is exactly 1.0
                self.assertEqual(
                    prepared.aspect_ratio,
                    1.0,
                    f"Aspect ratio should be exactly 1.0, not {prepared.aspect_ratio}",
                )

                # Double-check by calculating aspect ratio from dimensions
                calculated_aspect = round(sample.image.size[0] / sample.image.size[1], 2)
                self.assertEqual(
                    calculated_aspect,
                    1.0,
                    f"Calculated aspect ratio should be 1.0, not {calculated_aspect}",
                )

    def test_pixel_resolution_calculations(self):
        """
        Test that pixel_resolution is calculated correctly for area-based resolutions.
        """
        # Mock StateTracker to prevent file operations
        StateTracker.get_args = MagicMock(
            return_value=MagicMock(aspect_bucket_alignment=64, aspect_bucket_rounding=2, output_dir="/tmp")
        )
        StateTracker.set_resolution_by_aspect = MagicMock()
        StateTracker.get_resolution_by_aspect = MagicMock(return_value=None)
        StateTracker._save_to_disk = MagicMock()

        test_cases = [
            (0.25, 512),  # 0.25 megapixels -> 512x512
            (0.5, 768),  # 0.5 megapixels -> 768x768
            (1.0, 1024),  # 1.0 megapixels -> 1024x1024
            (1.048576, 1024),  # ~1.0 megapixels -> 1024x1024
            (2.0, 1536),  # 2.0 megapixels -> 1536x1536
            (4.0, 2048),  # 4.0 megapixels -> 2048x2048
        ]

        for resolution, expected_pixel_res in test_cases:
            with self.subTest(resolution=resolution):
                StateTracker.get_data_backend_config = MagicMock(
                    return_value={
                        "crop": True,
                        "crop_style": "center",
                        "crop_aspect": "square",
                        "resolution": resolution,
                        "resolution_type": "area",
                    }
                )

                sample = TrainingSample(
                    self.test_image,
                    self.data_backend_id,
                    self.test_metadata,
                )

                self.assertEqual(
                    sample.pixel_resolution,
                    expected_pixel_res,
                    f"Resolution {resolution} should map to {expected_pixel_res}px, not {sample.pixel_resolution}px",
                )

    def test_square_crop_batch_consistency(self):
        """
        Test that multiple images in a batch all have exactly the same aspect ratio
        when using square crop, preventing the VAE cache error.
        """
        # Mock StateTracker to prevent file operations
        StateTracker.get_args = MagicMock(
            return_value=MagicMock(aspect_bucket_alignment=64, aspect_bucket_rounding=2, output_dir="/tmp")
        )
        StateTracker.set_resolution_by_aspect = MagicMock()
        StateTracker.get_resolution_by_aspect = MagicMock(return_value=None)
        StateTracker._save_to_disk = MagicMock()

        StateTracker.get_data_backend_config = MagicMock(
            return_value={
                "crop": True,
                "crop_style": "random",
                "crop_aspect": "square",
                "resolution": 1.048576,
                "resolution_type": "area",
                "target_downsample_size": 1.048576,
                "maximum_image_size": 1.048576,
            }
        )

        # Create a batch of images with different sizes
        batch_images = [
            Image.new("RGB", (1920, 1080), "white"),
            Image.new("RGB", (3883, 5825), "white"),
            Image.new("RGB", (5787, 3858), "white"),
            Image.new("RGB", (800, 600), "white"),
            Image.new("RGB", (4475, 6709), "white"),
        ]

        aspect_ratios = []
        sizes = []

        for i, img in enumerate(batch_images):
            sample = TrainingSample(
                img,
                self.data_backend_id,
                {"original_size": img.size},
                model=MagicMock(
                    MAXIMUM_CANVAS_SIZE=None,
                    get_transforms=MagicMock(return_value=lambda x: x),
                ),
            )

            prepared = sample.prepare()
            aspect_ratios.append(prepared.aspect_ratio)
            sizes.append(sample.image.size)

        # All aspect ratios should be exactly 1.0
        for i, ar in enumerate(aspect_ratios):
            self.assertEqual(ar, 1.0, f"Image {i} has aspect ratio {ar}, expected 1.0")

        # All sizes should be exactly (1024, 1024)
        for i, size in enumerate(sizes):
            self.assertEqual(size, (1024, 1024), f"Image {i} has size {size}, expected (1024, 1024)")

        # Verify that VAE cache check would pass
        first_aspect = aspect_ratios[0]
        for i, ar in enumerate(aspect_ratios[1:], 1):
            self.assertEqual(
                ar,
                first_aspect,
                f"Image {i} aspect ratio {ar} doesn't match first image {first_aspect}",
            )

    def test_small_image_upscaling_works(self):
        """Test that small images are properly upscaled to target resolution."""
        StateTracker.get_args = MagicMock(
            return_value=MagicMock(aspect_bucket_alignment=64, aspect_bucket_rounding=2, output_dir="/tmp")
        )
        StateTracker.set_resolution_by_aspect = MagicMock()
        StateTracker.get_resolution_by_aspect = MagicMock(return_value=None)

        # Test 1: Small non-square image with area resolution type, square crop
        StateTracker.get_data_backend_config = MagicMock(
            return_value={
                "crop": True,
                "crop_style": "center",
                "crop_aspect": "square",
                "resolution": 1.0,
                "resolution_type": "area",
            }
        )
        small_img = Image.new("RGB", (256, 128), "white")
        sample1 = TrainingSample(small_img, self.data_backend_id, {"original_size": (256, 128)})
        sample1.prepare()
        # Should be upscaled to square
        self.assertEqual(sample1.image.size[0], sample1.image.size[1], "Should result in square image")
        self.assertGreater(sample1.image.size[0], 256, "Small image should be upscaled from original 256x128")

        # Test 2: Small square image with pixel resolution type
        StateTracker.get_data_backend_config = MagicMock(
            return_value={
                "crop": False,
                "resolution": 512,
                "resolution_type": "pixel",
            }
        )
        small_square = Image.new("RGB", (128, 128), "white")
        sample2 = TrainingSample(small_square, self.data_backend_id, {"original_size": (128, 128)})
        sample2.prepare()
        # Should be upscaled maintaining square aspect
        self.assertEqual(sample2.image.size[0], sample2.image.size[1], "Square image should remain square after upscaling")
        self.assertGreaterEqual(min(sample2.image.size), 512, "Image should be upscaled to at least 512 on shortest edge")

        # Test 3: Small non-square image with pixel resolution type, no crop
        StateTracker.get_data_backend_config = MagicMock(
            return_value={
                "crop": False,
                "resolution": 1024,
                "resolution_type": "pixel",
            }
        )
        small_rect = Image.new("RGB", (200, 100), "white")  # 2:1 aspect
        sample3 = TrainingSample(small_rect, self.data_backend_id, {"original_size": (200, 100)})
        sample3.prepare()
        # Should be upscaled while maintaining 2:1 aspect
        aspect_ratio = sample3.image.size[0] / sample3.image.size[1]
        self.assertAlmostEqual(aspect_ratio, 2.0, places=1, msg="Aspect ratio should be preserved during upscaling")
        self.assertGreaterEqual(min(sample3.image.size), 1024, "Image should be upscaled to at least 1024 on shortest edge")

    def test_max_upscale_threshold_config(self):
        """Test that max_upscale_threshold configuration works correctly."""
        StateTracker.get_args = MagicMock(
            return_value=MagicMock(aspect_bucket_alignment=64, aspect_bucket_rounding=2, output_dir="/tmp")
        )
        StateTracker.set_resolution_by_aspect = MagicMock()
        StateTracker.get_resolution_by_aspect = MagicMock(return_value=None)

        # Create a small 256x256 image
        small_img = Image.new("RGB", (256, 256), "white")
        small_metadata = {"original_size": (256, 256)}

        # Test 1: No threshold (None) - should allow upscaling
        StateTracker.get_data_backend_config = MagicMock(
            return_value={
                "crop": True,
                "crop_style": "center",
                "crop_aspect": "random",
                "crop_aspect_buckets": [1.0, 0.5, 2.0],
                "resolution": 1024,
                "resolution_type": "pixel",
                "max_upscale_threshold": None,
            }
        )
        sample1 = TrainingSample(small_img, self.data_backend_id, small_metadata)
        available_buckets1 = sample1._trim_aspect_bucket_list()
        # With no threshold, all buckets should be available
        self.assertEqual(len(available_buckets1), 3, "All buckets should be available when threshold is None")

        # Test 2: With threshold of 0.2 (20%) - should filter out buckets requiring >20% upscale
        StateTracker.get_data_backend_config = MagicMock(
            return_value={
                "crop": True,
                "crop_style": "center",
                "crop_aspect": "random",
                "crop_aspect_buckets": [1.0, 0.5, 2.0],
                "resolution": 1024,
                "resolution_type": "pixel",
                "max_upscale_threshold": 0.2,
            }
        )
        sample2 = TrainingSample(small_img, self.data_backend_id, small_metadata)
        available_buckets2 = sample2._trim_aspect_bucket_list()
        # With 0.2 threshold, buckets requiring >20% upscale should be filtered
        # Since we're going from 256 to 1024, that's 4x scaling (300% upscale), so all buckets should be filtered
        self.assertEqual(len(available_buckets2), 0, "Buckets requiring >20% upscale should be filtered with threshold=0.2")

        # Test 3: With threshold of 4.0 (400%) - should allow upscaling up to 5x
        StateTracker.get_data_backend_config = MagicMock(
            return_value={
                "crop": True,
                "crop_style": "center",
                "crop_aspect": "random",
                "crop_aspect_buckets": [1.0, 0.5, 2.0],
                "resolution": 1024,
                "resolution_type": "pixel",
                "max_upscale_threshold": 4.0,
            }
        )
        sample3 = TrainingSample(small_img, self.data_backend_id, small_metadata)
        available_buckets3 = sample3._trim_aspect_bucket_list()
        # With 4.0 threshold, 4x scaling (300%) should be allowed
        # This should allow all the buckets since we're going from 256 to 1024 (4x = 300% < 400%)
        self.assertGreater(
            len(available_buckets3),
            0,
            "Buckets requiring <400% upscale should be available with threshold=4.0",
        )

    def test_non_square_crop_aspect_ratio_consistency(self):
        """Regression test: aspect_ratio must match target_size geometry after non-square crop."""
        StateTracker.get_args = MagicMock(
            return_value=MagicMock(aspect_bucket_alignment=64, aspect_bucket_rounding=2, output_dir="/tmp")
        )
        StateTracker.set_resolution_by_aspect = MagicMock()
        StateTracker.get_resolution_by_aspect = MagicMock(return_value=None)

        # Test with a small image that requires upscaling, cropping to a non-square aspect (e.g., 1.5 = 3:2)
        StateTracker.get_data_backend_config = MagicMock(
            return_value={
                "crop": True,
                "crop_style": "center",
                "crop_aspect": "random",
                "crop_aspect_buckets": [1.5],  # 3:2 aspect ratio
                "resolution": 1.0,
                "resolution_type": "area",
            }
        )

        # Small 2:1 image that needs upscaling to 3:2 target
        small_img = Image.new("RGB", (200, 100), "white")
        sample = TrainingSample(small_img, self.data_backend_id, {"original_size": (200, 100)})
        sample.prepare()

        # Verify aspect_ratio matches the target_size geometry, NOT the intermediary size
        target_aspect = round(sample.target_size[0] / sample.target_size[1], 2)
        reported_aspect = sample.aspect_ratio

        self.assertEqual(
            reported_aspect,
            target_aspect,
            f"aspect_ratio {reported_aspect} must match target_size aspect {target_aspect} "
            f"(target={sample.target_size}, intermediary={sample.intermediary_size})",
        )

        # Also verify the image was actually cropped to the target size
        self.assertEqual(
            sample.image.size,
            sample.target_size,
            f"Final image size must match target_size (got {sample.image.size}, expected {sample.target_size})",
        )

    def test_video_non_square_crop_aspect_ratio_consistency(self):
        """Regression test: aspect_ratio must match target_size geometry for video after non-square crop."""
        StateTracker.get_args = MagicMock(
            return_value=MagicMock(aspect_bucket_alignment=64, aspect_bucket_rounding=2, output_dir="/tmp")
        )
        StateTracker.set_resolution_by_aspect = MagicMock()
        StateTracker.get_resolution_by_aspect = MagicMock(return_value=None)

        # Test with a small video that requires upscaling, cropping to a non-square aspect (e.g., 1.5 = 3:2)
        StateTracker.get_data_backend_config = MagicMock(
            return_value={
                "crop": True,
                "crop_style": "center",
                "crop_aspect": "random",
                "crop_aspect_buckets": [1.5],  # 3:2 aspect ratio
                "resolution": 1.0,
                "resolution_type": "area",
            }
        )

        # Small 2:1 video (4 frames, 200x100) that needs upscaling to 3:2 target
        video_data = np.zeros((4, 100, 200, 3), dtype=np.uint8)  # Shape: (frames, H, W, C)
        sample = TrainingSample(
            video_data,
            self.data_backend_id,
            {"original_size": (200, 100)},
            model=MagicMock(MAXIMUM_CANVAS_SIZE=None, get_transforms=MagicMock()),
        )
        sample.prepare()

        # Verify aspect_ratio matches the target_size geometry, NOT the intermediary size
        target_aspect = round(sample.target_size[0] / sample.target_size[1], 2)
        reported_aspect = sample.aspect_ratio

        self.assertEqual(
            reported_aspect,
            target_aspect,
            f"Video aspect_ratio {reported_aspect} must match target_size aspect {target_aspect} "
            f"(target={sample.target_size}, intermediary={sample.intermediary_size})",
        )

        # Also verify the video was actually cropped to the target size
        # Video shape is (frames, H, W, C), so check dimensions [1] and [2]
        video_size = (sample.image.shape[2], sample.image.shape[1])  # (W, H)
        self.assertEqual(
            video_size,
            sample.target_size,
            f"Final video size must match target_size (got {video_size}, expected {sample.target_size})",
        )

        # Verify frame count is preserved
        self.assertEqual(sample.image.shape[0], 4, "Frame count should be preserved")

    def test_invalid_image_dimensions_rejected(self):
        """Test that images with invalid dimensions (0 or negative) are rejected."""
        from simpletuner.helpers.multiaspect.image import MultiaspectImage

        # Test pixel_edge with zero width
        with self.assertRaises(ValueError) as context:
            MultiaspectImage.calculate_new_size_by_pixel_edge(1.0, 512, (0, 600))
        self.assertIn("Invalid image dimensions", str(context.exception))

        # Test pixel_edge with zero height
        with self.assertRaises(ValueError) as context:
            MultiaspectImage.calculate_new_size_by_pixel_edge(1.0, 512, (800, 0))
        self.assertIn("Invalid image dimensions", str(context.exception))

        # Test pixel_area with negative width
        with self.assertRaises(ValueError) as context:
            MultiaspectImage.calculate_new_size_by_pixel_area(1.0, 1.0, (-1, 600))
        self.assertIn("Invalid image dimensions", str(context.exception))

        # Test pixel_area with negative height
        with self.assertRaises(ValueError) as context:
            MultiaspectImage.calculate_new_size_by_pixel_area(1.0, 1.0, (800, -1))
        self.assertIn("Invalid image dimensions", str(context.exception))


# Helper mock classes and functions
class MockCropper:
    def __init__(self, image, image_metadata):
        self.image = image
        self.image_metadata = image_metadata

    def crop(self, width, height):
        return self.image.crop((0, 0, width, height)), (0, 0, width, height)


def mock_resize_helper(aspect_ratio, resolution):
    # Simulates resizing logic
    width, height = resolution, int(resolution / aspect_ratio)
    return width, height, aspect_ratio


if __name__ == "__main__":
    unittest.main()
