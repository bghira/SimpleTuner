"""Prepare supervised text records and check their actual training token budgets."""

import json
import math
import os
import tempfile
from itertools import islice
from pathlib import Path


def add_parser(commands):
    parser = commands.add_parser("text", help="Import and inspect supervised text datasets")
    actions = parser.add_subparsers(dest="action", required=True)
    source = actions.add_parser("import", help="Stream a Hugging Face dataset split into local JSONL")
    source.add_argument("dataset", help="Dataset repository or local dataset directory")
    source.add_argument("output", type=Path, help="New .jsonl file")
    source.add_argument("--subset")
    source.add_argument("--split", default="train")
    source.add_argument("--revision")
    source.add_argument(
        "--column", action="append", metavar="TARGET=SOURCE", help="Keep and rename a column. Repeat for each field."
    )
    inspect = actions.add_parser("inspect", help="Count training tokens with the Qwen4 processor, without model weights")
    inspect.add_argument("folder", type=Path)
    inspect.add_argument("--record-file")
    inspect.add_argument("--model", type=Path, help="Local Qwen4 processor directory. Defaults to the pinned release.")
    inspect.add_argument(
        "--trust-remote-code",
        action="store_true",
        required=True,
        help="Allow the checkpoint's tokenizer and processor code to run",
    )
    inspect.add_argument("--context-length", type=int)
    for command in (source, inspect):
        command.add_argument("--limit", type=int, help="Only process the first N records")
        command.set_defaults(func=run)


def run(args):
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive")
    try:
        if args.action == "import":
            return import_split(args)
        return inspect_tokens(args)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc


def import_split(args):
    from datasets import load_dataset

    from simpletuner.helpers.data_backend.records import parse_record

    target = args.output.absolute()
    if target.suffix != ".jsonl" or target.exists():
        raise ValueError("Choose a new .jsonl file.")
    columns = {}
    for pair in args.column or ():
        key, _, source = pair.partition("=")
        if not key or not source or key in columns:
            raise ValueError("Specify each --column TARGET=SOURCE once.")
        columns[key] = source
    rows = load_dataset(args.dataset, name=args.subset, revision=args.revision, split=args.split, streaming=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    root = target.parent.resolve()
    with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, encoding="utf-8") as output:
        for count, row in enumerate(islice(rows, args.limit), 1):
            if columns:
                if not set(columns.values()).issubset(row):
                    raise ValueError(f"Missing mapped column on row {count}.")
                row = {key: row[name] for key, name in columns.items()}
            try:
                line = json.dumps({k: v for k, v in row.items() if v is not None}, ensure_ascii=False)
                parse_record(line, kind="text", root=root)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Row {count} cannot be imported. {exc}") from exc
            output.write(line + "\n")
        if not count:
            raise ValueError("The selected split is empty.")
        output.flush()
        # Publish only a complete file, without overwriting an existing dataset.
        os.link(output.name, target)
    print(f"Imported {count} records.")
    return 0


def inspect_tokens(args):
    from huggingface_hub import snapshot_download

    from simpletuner.helpers.data_backend.records import load_record_media, parse_record, record_files, record_lines
    from simpletuner.helpers.models.qwen4.model import DEFAULT_CONTEXT_LENGTH, REPO, REVISION, encode_record, load_processor

    limit = args.context_length if args.context_length is not None else DEFAULT_CONTEXT_LENGTH
    if not 2 <= limit <= 1048576:
        raise ValueError("Choose a context length between 2 and 1048576.")
    path = args.model or snapshot_download(REPO, revision=REVISION, allow_patterns=["*.py", "*.json", "tiktoken.model"])
    processor, encoder = load_processor(path)
    root = args.folder.resolve()
    lengths = []
    supervised = 0
    overflow = 0
    for file in record_files(root, args.record_file):
        for number, _, line in record_lines(file):
            if not line.strip():
                continue
            try:
                row = load_record_media(parse_record(line, kind="text", root=root))
                labels = encode_record(row, encoder, processor, None)["labels"]
            except ValueError as exc:
                raise ValueError(f"{file.name}:{number}: {exc}") from exc
            lengths.append(labels.numel())
            supervised += int(labels[:, 1:].ne(-100).sum())
            if lengths[-1] > limit:
                overflow += 1
                if overflow <= 5:
                    print(f"{file.name}:{number} exceeds the limit ({lengths[-1]} tokens)")
            if len(lengths) == args.limit:
                break
        if len(lengths) == args.limit:
            break
    if not lengths:
        raise ValueError("No records found.")
    lengths.sort()
    print(f"{len(lengths)} examples, {sum(lengths)} tokens, {supervised} supervised")
    print(
        f"Median {lengths[(len(lengths)-1)//2]}, p95 {lengths[math.ceil(len(lengths)*0.95)-1]}, maximum {lengths[-1]} tokens"
    )
    print(f"{overflow} {'example' if overflow == 1 else 'examples'} over {limit} tokens")
    return int(overflow > 0)
