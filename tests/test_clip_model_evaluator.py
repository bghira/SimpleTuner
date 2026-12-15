import unittest
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from transformers import CLIPConfig, CLIPImageProcessor, CLIPModel, CLIPProcessor, CLIPTokenizer

from simpletuner.helpers.training.evaluation import CLIPModelEvaluator


class CLIPModelEvaluatorTests(unittest.TestCase):
    def test_scores_paired_projected_features(self):
        encoder = dict(hidden_size=8, intermediate_size=16, num_attention_heads=2, num_hidden_layers=1)
        config = CLIPConfig(
            projection_dim=4,
            text_config=dict(**encoder, vocab_size=4, eos_token_id=1),
            vision_config=dict(**encoder, image_size=8, patch_size=4),
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model = CLIPModel(config).eval()
        processor = CLIPProcessor(
            image_processor=CLIPImageProcessor(size={"shortest_edge": 8}, crop_size={"height": 8, "width": 8}),
            tokenizer=CLIPTokenizer(vocab={"<|startoftext|>": 0, "<|endoftext|>": 1, "a</w>": 2, "b</w>": 3}),
        )
        images = [Image.new("RGB", (8, 8), color) for color in ("red", "blue")]
        prompts = ["a", "b"]
        with torch.no_grad():
            output = model(**processor(images=images, text=prompts, return_tensors="pt"))
        expected = (100 * (output.image_embeds * output.text_embeds).sum(dim=-1).mean()).clamp_min(0)
        self.assertGreater(expected.item(), 0)
        with TemporaryDirectory(prefix="openai-clip-") as model_dir:
            model.save_pretrained(model_dir)
            processor.save_pretrained(model_dir)
            actual = CLIPModelEvaluator(model_dir).evaluate(images, prompts)
        torch.testing.assert_close(actual, expected)
