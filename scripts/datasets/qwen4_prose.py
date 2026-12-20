"""Build author-disjoint continuation examples for the Qwen4 quickstart."""

import json
import random
from pathlib import Path

from huggingface_hub import hf_hub_download

INSTRUCTION = "Continue this scene in the same voice for about 120 words. Return only the continuation."


def continuation(text, *, long_context):
    paragraphs = text.split("\n\n")
    answer = []
    words = 0
    while paragraphs and words < 100:
        answer.append(paragraphs.pop())
        words += len(answer[-1].split())
    if words > 180 or not paragraphs:
        return None
    if long_context:
        if sum(len(p.split()) for p in paragraphs) < 5500:
            return None
    else:
        paragraphs = paragraphs[-2:]
        if not 40 <= sum(len(p.split()) for p in paragraphs) <= 300:
            return None
    return {
        "prompt": INSTRUCTION + "\n\n" + "\n\n".join(paragraphs),
        "completion": "\n\n".join(reversed(answer)),
    }


def main():
    source = hf_hub_download(
        "schneewolflabs/fundgrube",
        "data/train.jsonl",
        repo_type="dataset",
        revision="fdef4e5fd45b56590f34e0373974b2b929d42a45",
    )
    with open(source, encoding="utf-8") as stream:
        chapters = [json.loads(line) for line in stream]
    random.Random(42).shuffle(chapters)
    for name, limit in (("train", 128), ("dev", 12), ("long", 8)):
        records = []
        for chapter in chapters:
            if (chapter["author"] == "Eliot, George") != (name == "dev"):
                continue
            if name == "train" and chapter["n_words"] >= 5500:
                continue
            record = continuation(chapter["text"], long_context=name == "long")
            if record:
                records.append(json.dumps(record, ensure_ascii=False))
            if len(records) == limit:
                break
        if len(records) != limit:
            raise ValueError(f"Found only {len(records)} examples for {name}")
        folder = Path("data/qwen4") / name
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "scenes.jsonl").open("x", encoding="utf-8") as output:
            output.write("\n".join(records) + "\n")
        print(f"{name}: {len(records)} scenes")


if __name__ == "__main__":
    main()
