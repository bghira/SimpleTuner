"""Validation precomputation must use the same cache keys as preview generation."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from PIL import Image

from simpletuner.helpers.models.common import TextEmbedCacheKey
from simpletuner.helpers.training.validation import (
    Validation,
    _validation_negative_prompt_record,
    prepare_validation_prompt_list,
)
from tests.test_text_embeds import _DummyThread, _make_cache


class TestValidationEmbedCacheKeys(unittest.TestCase):
    def test_library_mixes_text_and_relative_image_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "source.png"
            Image.new("L", (3, 4), 87).save(image_path)
            library = root / "prompts.json"
            library.write_text(
                json.dumps(
                    {
                        "plain": "draw a tree",
                        "edit": {"prompt": "restyle", "image_path": "source.png", "pipeline_options": {"strength": 0.7}},
                    }
                )
            )
            args = SimpleNamespace(
                model_family="edit",
                validation_disable_unconditional=True,
                validation_prompt=None,
                validation_prompt_library=False,
                user_prompt_library=str(library),
                controlnet=False,
                control=False,
                validation_using_datasets=False,
            )
            model = Mock()
            model.uses_text_embeddings_cache.return_value = False
            model.requires_conditioning_validation_inputs.return_value = False
            with (
                patch("simpletuner.helpers.training.validation.StateTracker.get_args", return_value=args),
                patch(
                    "simpletuner.helpers.training.validation.StateTracker.get_validation_sample_images", return_value=None
                ),
            ):
                metadata = prepare_validation_prompt_list(args, None, model)
                validation = Validation.__new__(Validation)
                validation.validation_prompt_metadata = metadata
                plain, edit = validation._prepare_validation_work_items(metadata["validation_prompts"])
                self.assertIsNone(plain.pipeline_options)
                self.assertEqual(edit.pipeline_options, {"strength": 0.7})
                self.assertEqual((plain.shortname, plain.conditioning), ("plain", None))
                self.assertEqual((edit.shortname, edit.prompt, edit.image_path), ("edit", "restyle", str(image_path)))
                self.assertEqual(edit.conditioning.getpixel((0, 0)), (87, 87, 87))
                image_path.unlink()
                with self.assertRaises(FileNotFoundError):
                    prepare_validation_prompt_list(args, None, model)

    def test_precomputed_negative_prompts_can_be_loaded_without_an_encoder(self):
        for key_type in (TextEmbedCacheKey.CAPTION, TextEmbedCacheKey.DATASET_AND_FILENAME):
            for negative_prompt in ("", "blurry image"):
                with self.subTest(key_type=key_type, negative_prompt=negative_prompt):
                    args = SimpleNamespace(
                        model_family="flux3_image",
                        model_flavour="klein-base",
                        validation_disable_unconditional=False,
                        validation_prompt="a photograph of a toy",
                        validation_prompt_library=False,
                        user_prompt_library=None,
                        validation_negative_prompt=negative_prompt,
                        controlnet=False,
                        control=False,
                        validation_using_datasets=False,
                    )
                    cache = _make_cache(key_type)
                    cache.model_type = "flux3_image"
                    model = cache.model
                    model.uses_text_embeddings_cache = lambda: True
                    model.requires_conditioning_validation_inputs = lambda: False
                    model.validation_negative_prompt_requires_prompt_context = lambda: False
                    model.should_precompute_validation_negative_prompt = lambda: True
                    model.uses_validation_negative_prompt = lambda: True
                    model.log_model_devices = lambda: None
                    model.unpack_text_embeddings_from_cache = lambda embeddings: embeddings
                    model.VALIDATION_REQUIRES_EMPTY_NEGATIVE_PROMPT = True
                    cache._encode_text_batch = Mock(return_value={"prompt_embeds": torch.ones(1, 2, 3)})
                    stored = {}
                    cache.save_to_cache = lambda filename, embeddings: stored.__setitem__(filename, embeddings)

                    def load(filename):
                        if filename not in stored:
                            raise FileNotFoundError(filename)
                        return stored[filename]

                    cache.data_backend.torch_load = load
                    with (
                        patch("simpletuner.helpers.caching.text_embeds.Thread", return_value=_DummyThread()),
                        patch("simpletuner.helpers.training.validation.StateTracker.get_args", return_value=args),
                        patch(
                            "simpletuner.helpers.training.validation.StateTracker.get_validation_sample_images",
                            return_value=None,
                        ),
                    ):
                        prepare_validation_prompt_list(args, cache, model)
                        cache._encode_text_batch.side_effect = AssertionError("The encoder was unloaded")
                        negative_input = (
                            _validation_negative_prompt_record(args, model, negative_prompt, "validation")
                            if cache._requires_path_based_keys
                            else negative_prompt
                        )
                        result = cache.compute_embeddings_for_prompts(
                            [negative_input], is_validation=True, load_from_cache=True, is_negative_prompt=True
                        )
                    torch.testing.assert_close(result["prompt_embeds"], torch.ones(1, 2, 3))
