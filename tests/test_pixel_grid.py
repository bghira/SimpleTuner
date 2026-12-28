import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import ToTensor

from simpletuner.helpers.image_manipulation.pixel_grid import PixelAnalysis
from simpletuner.helpers.image_manipulation.training_sample import TrainingSample
from simpletuner.helpers.training.collate import conditioning_pixels, pixel_batch
from simpletuner.helpers.training.state_tracker import StateTracker


def art(size=8):
    cells = np.random.default_rng(2026).integers(0, 256, size=(9, 12, 3), dtype=np.uint8)
    return Image.fromarray(cells.repeat(size, 0).repeat(size, 1))


class TestPixelGrid(unittest.TestCase):
    def test_shifted_and_non_power_of_two_grids(self):
        for size in (2, 3, 5, 8, 16):
            image = art(size)
            for left in range(size):
                for top in range(size):
                    shifted = image.crop((left, top, image.width, image.height))
                    grid = PixelAnalysis.grid(shifted)
                    self.assertEqual(grid.pixel_size, size)
                    self.assertEqual(grid.offset, (-top % size, -left % size))
                    self.assertEqual(grid.boundary_fraction, (1, 1))
                    y, x = grid.aligned_crop((2 * size, 3 * size), shifted.size, (5 * size, 4 * size))
                    self.assertEqual(((top + y) % size, (left + x) % size), (0, 0))
                    self.assertLessEqual(abs(y - 2 * size), size / 2)
                    self.assertLessEqual(abs(x - 3 * size), size / 2)

    def test_fraction_is_measured_per_cell_and_shift_is_directional(self):
        shifted = art().crop((2, 1, 90, 65))
        grid = PixelAnalysis.grid(shifted, 8)
        self.assertEqual(grid.offset, (7, 6))
        self.assertEqual(grid.crop_shift, (-1, -2))
        self.assertEqual(grid.cell_mismatch.shape, (8, 11))
        np.testing.assert_array_equal(grid.cell_mismatch, 1 - (7 * 6) / 64)
        self.assertEqual(grid.aligned_crop((8, 8), shifted.size, (32, 32)), (7, 6))
        self.assertEqual(grid.aligned_crop((0, 0), shifted.size, (32, 32)), (7, 6))
        self.assertEqual(grid.aligned_crop((32, 56), shifted.size, (32, 32)), (31, 54))
        with self.assertRaisesRegex(ValueError, "No whole-cell"):
            grid.aligned_crop((0, 0), shifted.size, shifted.size)
        with self.assertRaisesRegex(ValueError, "whole"):
            grid.aligned_crop((0, 0), shifted.size, (29, 32))

    def test_explicit_size_preserved_and_incompatible_sizes_rejected(self):
        image = art()
        grid = PixelAnalysis.grid(image, 4)
        self.assertEqual((grid.pixel_size, grid.inferred_size), (4, 8))
        self.assertFalse(grid.cell_mismatch.any())
        wrong = PixelAnalysis.grid(image, 16)
        self.assertTrue(all(value < 1 for value in wrong.boundary_fraction))
        with self.assertRaisesRegex(ValueError, "inside"):
            wrong.aligned_crop((0, 0), image.size, (32, 32))
        for size in (0, True, 2.5, 1000):
            with self.assertRaises(ValueError):
                PixelAnalysis.grid(image, size)

    def test_insufficient_or_inconsistent_evidence(self):
        image = art()
        solid = Image.new("RGB", (64, 64))
        stripes = image.crop((0, 0, 96, 1)).resize((96, 64))
        rectangle = image.resize((96, 36), Image.Resampling.NEAREST)
        noise = art(1)
        for example in (solid, stripes, rectangle, noise, image.crop((0, 0, 24, 24))):
            self.assertIsNone(PixelAnalysis.grid(example))
        known = PixelAnalysis.grid(solid, 8)
        self.assertEqual(known.boundary_fraction, (None, None))
        self.assertEqual(known.aligned_crop((3, 6), solid.size, (32, 32)), (0, 8))
        image.putpixel((10, 10), (0, 0, 0))
        self.assertIsNone(PixelAnalysis.grid(image))
        damaged = PixelAnalysis.grid(image, 8)
        self.assertEqual(damaged.cell_mismatch[1, 1], 1 / 64)
        self.assertEqual(np.count_nonzero(damaged.cell_mismatch), 1)
        self.assertEqual(damaged.offset, (0, 0))


class TestPixelGridTraining(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(get_transforms=ToTensor, requires_pixel_size=True)
        self.image = art().crop((2, 1, 90, 65))
        self.config = dict(resolution=32, resolution_type="pixel", crop=True, crop_style="random")
        self.meta = dict(
            original_size=self.image.size,
            target_size=(32, 32),
            intermediary_size=self.image.size,
            crop_coordinates=(8, 8),
            aspect_ratio=1,
            prepared_geometry=True,
        )
        self.enterContext(
            patch.object(
                StateTracker, "get_args", return_value=SimpleNamespace(aspect_bucket_alignment=8, aspect_bucket_rounding=2)
            )
        )

    def test_native_pixels_resize_normally_and_sample_labels_win(self):
        native = dict(self.meta, image_path="a.png", intermediary_size=(32, 32), crop_coordinates=(0, 0))
        labelled = dict(native, image_path="b.png", json_metadata={"pixel_size": 4})
        examples = [{"json_metadata": {"keep": True}}, {}, {"pixel_size": 8}]
        image = art().crop((0, 0, 32, 32))

        def read_samples(*args, **kwargs):
            return [dict(native, image=self.image), dict(labelled, image=image), dict(labelled, image=image)]

        dataset = SimpleNamespace(config=dict(self.config, crop=False, pixel_size=1), read_samples=read_samples)
        with patch.object(PixelAnalysis, "grid", wraps=PixelAnalysis.grid) as detect:
            pixels = pixel_batch(["a.png", "b.png", "b.png"], "test", self.model, dataset=dataset, grid_examples=examples)
        self.assertEqual([call.args[1] for call in detect.call_args_list], [4, 8])
        self.assertEqual(examples[0]["json_metadata"], {"keep": True, "pixel_size": 1})
        self.assertNotIn("pixel_grid_crop", examples[0])
        self.assertEqual([item["json_metadata"]["pixel_size"] for item in examples], [1, 4, 8])
        baseline = pixel_batch(["a.png", "b.png", "b.png"], "test", self.model, dataset=dataset)
        torch.testing.assert_close(pixels, baseline)

    def test_target_and_reference_share_actual_crop(self):
        records = [dict(self.meta, image_path="a.png", image=self.image)]
        dataset = SimpleNamespace(id="test", config=self.config, read_samples=lambda *args, **kwargs: records)
        examples = [{"image_path": "a.png"}]
        (target,) = pixel_batch(["a.png"], "test", self.model, dataset=dataset, grid_examples=examples)
        self.assertEqual(examples[0]["json_metadata"]["pixel_size"], 8)
        self.assertEqual(examples[0]["crop_coordinates"], (7, 6))
        torch.testing.assert_close(target, ToTensor()(self.image.crop((6, 7, 38, 39))))
        # The reference has no grid. It must reuse the target's geometry.
        reference = Image.linear_gradient("L").resize(self.image.size).convert("RGB")
        sample = TrainingSample(
            image=reference,
            image_metadata=dict(self.meta),
            data_backend_id="ref",
            image_path="ref.png",
            data_backend_config={**self.config, "crop": False},
            conditioning_type="reference_strict",
            model=self.model,
        )
        (paired,) = conditioning_pixels([(sample, "a.png", examples[0])], dataset=dataset, model=self.model)
        torch.testing.assert_close(paired, ToTensor()(reference.crop((6, 7, 38, 39))))
        self.assertEqual(sample.image_metadata["crop_coordinates"], (8, 8))
        sample.image = reference.resize((32, 32))
        with self.assertRaisesRegex(ValueError, "same canvas"):
            conditioning_pixels([(sample, "a.png", examples[0])], dataset=dataset, model=self.model)

    def test_vae_preparation_uses_native_grid_without_model_support(self):
        from simpletuner.helpers.caching.vae import prepare_sample

        raw = SimpleNamespace(get_transforms=ToTensor)
        prepared, offset, _ = prepare_sample(
            self.image,
            "vae-test",
            "example.png",
            raw,
            metadata=dict(self.meta),
            config={**self.config, "align_pixel_grid": True},
        )
        self.assertEqual(offset, (7, 6))
        self.assertEqual(prepared.tobytes(), self.image.crop((6, 7, 38, 39)).tobytes())

    def test_native_center_and_seeded_random_crops(self):
        for style in ("center", "random"):
            origins = []
            for _ in range(2):
                sample = TrainingSample(
                    image=self.image,
                    image_metadata=dict(self.meta, prepared_geometry=False),
                    data_backend_id="test",
                    data_backend_config=dict(self.config, crop_style=style),
                    rng=random.Random(5),
                    model=self.model,
                )
                size, _ = sample.align_pixel_grid(8)
                prepared = sample.prepare()
                self.assertEqual(size, 8)
                self.assertFalse(PixelAnalysis.grid(prepared.image, 8).cell_mismatch.any())
                origins.append(prepared.crop_coordinates)
            self.assertEqual(origins[0], origins[1])

    def test_unusable_grid_is_rejected_before_interpolation(self):
        def sample(image, **options):
            return TrainingSample(
                image=image,
                image_metadata=dict(self.meta),
                data_backend_id="test",
                data_backend_config={**self.config, **options},
                model=self.model,
            )

        with self.assertRaisesRegex(ValueError, "Cannot infer pixel_size"):
            sample(Image.new("RGB", self.image.size)).align_pixel_grid(None)
        with self.assertRaisesRegex(ValueError, "native crops"):
            sample(self.image, crop=False).align_pixel_grid(8)
        with self.assertRaisesRegex(ValueError, "No whole-cell"):
            sample(art().crop((1, 0, 33, 32))).align_pixel_grid(8)

    def test_repeated_path_preserves_each_prepared_crop_center(self):
        image = art(8)
        # Two occurrences of one path with different crops in a half-sized view.
        examples = [
            dict(
                self.meta,
                image_path="a.png",
                original_size=image.size,
                intermediary_size=(48, 36),
                crop_coordinates=(2, left),
                json_metadata={"pixel_size": 8},
            )
            for left in (0, 16)
        ]
        dataset = SimpleNamespace(
            config=self.config,
            read_samples=lambda *args, **kwargs: [dict(self.meta, image_path="a.png"), dict(self.meta, image_path="a.png")],
        )
        actual = pixel_batch(
            ["a.png", "a.png"],
            "test",
            self.model,
            dataset=dataset,
            decoded_images={"a.png": image},
            grid_examples=examples,
        )
        self.assertEqual([example["crop_coordinates"] for example in examples], [(16, 16), (16, 48)])
        expected = [ToTensor()(image.crop((x, 16, x + 32, 48))) for x in (16, 48)]
        torch.testing.assert_close(actual, torch.stack(expected))
