import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from simpletuner.cli.text import import_split, inspect_tokens


class TextPreparationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root / "train.jsonl"
        self.args = SimpleNamespace(
            dataset="example/data",
            subset="qa",
            revision="v2",
            split="train",
            limit=2,
            output=self.out,
            column=["prompt=q", "completion=a"],
            folder=self.root,
            record_file=None,
            model=self.root,
            context_length=3,
        )

    def test_import_columns_and_limit_never_overwrite(self):
        rows = [{"q": "Question", "a": "Answer", "metadata": "unused"}] * 3
        with patch("datasets.load_dataset", return_value=iter(rows)) as load:
            self.assertEqual(import_split(self.args), 0)
            load.assert_called_once_with("example/data", name="qa", split="train", revision="v2", streaming=True)
            with self.assertRaises(ValueError):
                import_split(self.args)
        self.assertEqual(
            [json.loads(s) for s in self.out.read_text().splitlines()], [{"prompt": "Question", "completion": "Answer"}] * 2
        )

    def test_partial_import_never_enters_training(self):
        with patch("datasets.load_dataset", return_value=[dict(q="q", a="a"), dict(q="q")]):
            with self.assertRaisesRegex(ValueError, "row 2"):
                import_split(self.args)
        self.assertFalse(list(self.root.iterdir()))

    def test_inspect_uses_training_masks_and_reports_overflow(self):
        import torch

        self.out.write_text('{"prompt":"Q","completion":"A"}\n{"text":"test"}\n')

        class Processor:
            tokenizer = SimpleNamespace(eos_token_id=9, tokenize_segment=lambda text, **kwargs: [4])

            def __call__(self, *, input_ids, **kwargs):
                return {"input_ids": torch.tensor([input_ids])}

        encoder = SimpleNamespace(render_tokens_and_labels=lambda *args, **kwargs: ([1, 2, 3, 4], [-100, -100, 3, 4]))
        with (
            patch("simpletuner.helpers.models.qwen4.model.load_processor", return_value=(Processor(), encoder)),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(inspect_tokens(self.args), 1)
        self.assertIn("2 examples, 6 tokens, 3 supervised", output.getvalue())
        self.assertIn("train.jsonl:1", output.getvalue())
        self.assertIn("1 example over 3 tokens", output.getvalue())
