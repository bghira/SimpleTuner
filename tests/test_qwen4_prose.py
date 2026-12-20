import json
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.datasets import qwen4_prose


class Qwen4ProseTests(unittest.TestCase):
    def test_continuation_preserves_whole_paragraphs(self):
        context = "scene " * 40
        answer = "last " * 70 + "\n\n" + "line " * 40
        text = "\n\n".join(["earlier " * 5500, context, context, answer])
        short = qwen4_prose.continuation(text, long_context=False)
        long = qwen4_prose.continuation(text, long_context=True)
        self.assertNotIn("earlier", short["prompt"])
        self.assertIn("earlier", long["prompt"])
        for row in (short, long):
            self.assertNotIn("last", row["prompt"])
            self.assertEqual(row["completion"], answer)
        self.assertIsNone(qwen4_prose.continuation(context + "\n\n" + "end " * 181, long_context=False))

    def test_author_holdout_and_separate_long_chapters(self):
        with TemporaryDirectory() as tmp, chdir(tmp):
            source = Path("chapters.jsonl")
            with source.open("w") as output:
                for name, count, size in (("train", 128, 60), ("dev", 12, 60), ("long", 8, 5500)):
                    for i in range(count):
                        chapter = {
                            "author": "Eliot, George" if name == "dev" else "Other",
                            "text": "context " * size + "\n\n" + f"{name}-{i} " * 100,
                            "n_words": size + 100,
                        }
                        print(json.dumps(chapter), file=output)
            with patch.object(qwen4_prose, "hf_hub_download", return_value=source):
                qwen4_prose.main()
                with self.assertRaises(FileExistsError):
                    qwen4_prose.main()
            for name, count in (("train", 128), ("dev", 12), ("long", 8)):
                lines = Path(f"data/qwen4/{name}/scenes.jsonl").read_text().splitlines()
                self.assertEqual(len(set(lines)), count)
                self.assertTrue(all(json.loads(line)["completion"].startswith(name) for line in lines))
