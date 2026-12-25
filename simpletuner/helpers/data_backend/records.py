"""Local records for multimodal training."""

import csv
import hashlib
import json
import tempfile
from pathlib import Path

import ijson

from simpletuner.helpers.data_backend.dataset_types import DatasetType, parse_positive_train_batch_size, selected_dataset_ids
from simpletuner.helpers.training import audio_file_extensions, image_file_extensions, video_file_extensions

MEDIA_EXTENSIONS = {
    "images": image_file_extensions - video_file_extensions - audio_file_extensions,
    "videos": video_file_extensions,
}


RECORD_FAMILIES = {"qwen4": DatasetType.TEXT, "clef2": DatasetType.DECISION}
RECORD_TYPES = frozenset(RECORD_FAMILIES.values())


def validate_record_datasets(datasets, family, eval_dataset_id=None):
    active = [d for d in datasets if not (d.get("disabled") or d.get("disable"))]
    records = [d for d in active if d.get("dataset_type") in RECORD_TYPES]
    expected = RECORD_FAMILIES.get(family)
    if not records and expected is None:
        return False
    if not family:
        expected = records[0]["dataset_type"]
    if (
        expected is None
        or not records
        or any(d.get("dataset_type") not in (expected, DatasetType.TEXT_EMBEDS) for d in active)
    ):
        raise ValueError(
            "Select the matching record dataset for the model family. Include media in the records and disable separate media and caption datasets."
        )
    ids = {dataset.get("id") for dataset in records}
    selected = selected_dataset_ids(eval_dataset_id)
    if missing := selected - ids:
        raise ValueError(f"Unknown or disabled eval_dataset_id: {', '.join(sorted(missing))}")
    if not ids - selected:
        raise ValueError("Leave at least one enabled record dataset for training.")
    for dataset in records:
        validate_record_source(dataset)
    return True


def validate_record_source(dataset):
    root = dataset.get("instance_data_dir")
    if dataset.get("type", "local") != "local" or not isinstance(root, str) or not root.strip():
        raise ValueError(f"Dataset {dataset.get('id')} requires a local instance_data_dir containing records.")
    if dataset.get("train_batch_size") not in (None, ""):
        parse_positive_train_batch_size(dataset["train_batch_size"], dataset.get("id"))
    if not isinstance(dataset.get("shuffle", True), bool):
        raise ValueError("Record shuffle must be a boolean.")
    if dataset.get("is_regularisation_data"):
        raise ValueError("Record datasets require supervised examples.")
    repeats = dataset.get("repeats", 0)
    if type(repeats) is not int or repeats < 0:
        raise ValueError("Record repeats must be a nonnegative integer.")


def referenced_media(record):
    for kind in MEDIA_EXTENSIONS:
        yield from record.get(kind, ())


def _resolve_media(record, root):
    """Resolve local media relative to the dataset folder, independent of the JSONL shard."""
    paths = {}
    for kind, extensions in MEDIA_EXTENSIONS.items():
        paths[kind] = []
        entries = record.get(kind, [])
        if not isinstance(entries, list):
            raise ValueError(f"{kind} must be a list of relative file paths.")
        for name in entries:
            if not isinstance(name, str) or not name.strip() or "\\" in name or "\x00" in name:
                raise ValueError(f"Invalid {kind} path.")
            relative = Path(name)
            if relative.is_absolute() or any(part.startswith(".") for part in relative.parts) or "://" in name:
                raise ValueError(f"Use visible {kind} files relative to the dataset folder.")
            if relative.suffix.lower().lstrip(".") not in extensions:
                raise ValueError(f"Unsupported {kind} file type for {name}.")
            path = root / relative
            if not path.is_file() or path.resolve() != path:
                raise ValueError(f"Missing or linked {kind} file: {name}.")
            paths[kind].append(path)
    return paths


def _validate_media_kwargs(record):
    options = record.get("media_kwargs", {})
    if not isinstance(options, dict) or (options and not any(record.get(k) for k in MEDIA_EXTENSIONS)):
        raise ValueError("media_kwargs must be an object for a record with images or videos.")
    for key in options:
        if key not in {"images_kwargs", "videos_kwargs", "fps", "num_frames", "do_sample_frames"}:
            raise ValueError(f"Unsupported media_kwargs key: {key}.")
    for kind in MEDIA_EXTENSIONS:
        nested = options.get(f"{kind}_kwargs", {})
        if not isinstance(nested, dict) or (nested and not record.get(kind)):
            raise ValueError(f"{kind}_kwargs requires {kind} and a processor settings object.")
        allowed = {"size", "do_resize"}
        if kind == "videos":
            allowed.update({"fps", "num_frames", "do_sample_frames", "cap_pixels_per_frame", "max_video_tokens"})
        if nested.keys() - allowed:
            raise ValueError(f"Unsupported {kind}_kwargs key.")
    sampling = {k: options[k] for k in ("fps", "num_frames", "do_sample_frames") if k in options}
    if sampling and (not record.get("videos") or sampling.keys() & options.get("videos_kwargs", {}).keys()):
        raise ValueError("Specify video sampling options only once, on records with videos.")
    sampling.update(options.get("videos_kwargs", {}))
    if "do_sample_frames" in sampling and not isinstance(sampling["do_sample_frames"], bool):
        raise ValueError("do_sample_frames must be a boolean.")
    if sampling.get("do_sample_frames") is False and ("fps" in sampling or "num_frames" in sampling):
        raise ValueError("Enable frame sampling to set fps or num_frames.")
    if "fps" in sampling and "num_frames" in sampling:
        raise ValueError("Choose either fps or num_frames for a video.")
    if "fps" in sampling and (type(sampling["fps"]) not in (int, float) or sampling["fps"] <= 0):
        raise ValueError("fps must be positive.")
    if "num_frames" in sampling:
        if type(sampling["num_frames"]) is not int or sampling["num_frames"] <= 0:
            raise ValueError("num_frames must be a positive integer.")
        # Qwen4's default frame rate conflicts with an explicit frame count.
        container = options if "num_frames" in options else options["videos_kwargs"]
        container["fps"] = None


def parse_record(line, *, kind, root):
    record = json.loads(line) if isinstance(line, (str, bytes)) else line
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object.")
    if kind == DatasetType.DECISION:
        record = _parse_decision(record)
    elif kind == DatasetType.TEXT:
        record = _parse_text(record)
    else:
        raise ValueError(f"Unsupported record type: {kind}")
    if {"images", "videos", "media_kwargs"}.intersection(record):
        record.update(_resolve_media(record, root))
        _validate_media_kwargs(record)
    return record


def _parse_decision(record):
    if "state" not in record:
        raise ValueError("Each decision needs a state.")
    questions, targets = record.get("questions"), record.get("targets")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("Expected a nonempty questions object.")
    if not isinstance(targets, dict) or not targets or targets.keys() - questions.keys():
        raise ValueError("Supply at least one target and use only question IDs in targets.")
    labels = {}
    for key, question in questions.items():
        if not _nonempty(key) or not isinstance(question, dict):
            raise ValueError("Each question needs a nonempty ID and a question object.")
        if isinstance(question.get("instructions"), str) and not question["instructions"].strip():
            raise ValueError(f"{key} needs nonempty instructions or omit the field.")
        kind, criteria = question.get("type"), question.get("criteria")
        if kind == "choice":
            if not isinstance(criteria, dict) or len(criteria) < 2 or not all(_nonempty(k) for k in criteria):
                raise ValueError(f"{key} needs at least two named choices.")
            options = criteria.keys()
        elif kind == "score":
            if not isinstance(criteria, list) or len(criteria) < 2:
                raise ValueError(f"{key} needs at least two ordered score levels.")
            options = range(len(criteria))
        elif kind == "noul":
            if criteria is not None and (not isinstance(criteria, dict) or criteria.keys() - {"true", "false"}):
                raise ValueError(f"{key} only accepts true and false criteria.")
            options = ("true", "false")
        else:
            raise ValueError(f"{key} must be a choice, score or noul question.")
        if key not in targets:
            continue
        label = targets[key]
        if kind == "noul" and isinstance(label, bool):
            label = str(label).lower()
        expected = int if kind == "score" else str
        if type(label) is not expected or label not in options:
            raise ValueError(f"Invalid target for {key}. Use a choice ID, zero-based score index or boolean.")
        labels[key] = str(label)
    return {**record, "targets": labels}


def record_schema(record):
    formats = {"text", "prompt", "messages", "instruction", "conversations"}.intersection(record)
    if len(formats) != 1 or ("completion" in record) != ("prompt" in record) or {"chosen", "rejected"} & record.keys():
        raise ValueError("Supply text, prompt and completion, messages, Alpaca or ShareGPT data.")
    return formats.pop()


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _conversation(record, schema):
    system = record.get("system")
    if system not in (None, "") and not _nonempty(system):
        raise ValueError("system must be text.")
    prefix = [{"role": "system", "content": system}] if system else []
    if schema == "messages":
        rows = record["messages"]
        return prefix + rows if isinstance(rows, list) else rows
    if schema == "conversations":
        rows = record["conversations"]
        if not isinstance(rows, list) or not all(isinstance(m, dict) for m in rows):
            raise ValueError("conversations must be a list of messages.")
        roles = {"human": "user", "gpt": "assistant", "system": "system"}
        return prefix + [{"role": roles.get(str(m["from"])), "content": m.get("value")} if "from" in m else m for m in rows]
    if schema == "instruction":
        prompt, extra, answer = record["instruction"], record.get("input"), record.get("output")
        if not _nonempty(prompt) or not _nonempty(answer) or (extra is not None and not isinstance(extra, str)):
            raise ValueError("Alpaca needs instruction and output text with optional input text.")
        if extra and extra.strip():
            prompt += "\n\n" + extra
    else:
        prompt, answer = record["prompt"], record["completion"]
        if isinstance(prompt, list) and isinstance(answer, list):
            if not prompt or not answer or not isinstance(answer[0], dict) or answer[0].get("role") != "assistant":
                raise ValueError("A conversational completion must start with an assistant message.")
            return prefix + prompt + answer
        if not _nonempty(prompt) or not _nonempty(answer):
            raise ValueError("Use two strings or two message lists for prompt and completion.")
    return prefix + [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]


def _content_parts(parts, role, media):
    normalized = []
    for part in parts:
        if not isinstance(part, dict):
            raise ValueError("Content blocks must be objects.")
        kind = part.get("type")
        if kind == "text" and _nonempty(part.get("text")):
            normalized.append({"type": "text", "text": part["text"]})
        elif role == "user" and kind in ("image", "video", "image_url", "video_url"):
            source = part.get(kind, part.get("path"))
            if isinstance(source, dict):
                source = source.get("url")
            kind = kind.removesuffix("_url")
            media[kind + "s"].append(source)
            normalized.append({"type": kind})
        else:
            raise ValueError("Use text blocks or local images and videos on user turns.")
    return normalized


def _validate_tool(tool):
    if isinstance(tool, dict) and tool.get("type", "function") == "function":
        function = tool.get("function", tool)
        if isinstance(function, dict) and _nonempty(function.get("name")):
            return
    raise ValueError("Each tool or tool call needs a function name.")


def _parse_text(record):
    schema = record_schema(record)
    if schema == "text":
        if not _nonempty(record["text"]):
            raise ValueError("text must be a nonempty string.")
        if any(record.get(k) for k in (*MEDIA_EXTENSIONS, "tools")):
            raise ValueError("Use a conversation for visuals or tools.")
        return record
    messages = _conversation(record, schema)
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list.")
    tools = record.get("tools", [])
    if not isinstance(tools, list):
        raise ValueError("tools must be a list of function definitions.")
    for tool in tools:
        _validate_tool(tool)
    result = {k: record[k] for k in ("images", "videos", "media_kwargs", "tools") if k in record}
    if schema == "prompt" and isinstance(record["completion"], list):
        result["completion_turns"] = len(record["completion"])
    result["messages"] = []
    media = {"images": [], "videos": []}
    expected = "user"
    pending = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError("Each message needs a role and content.")
        message = {k: v for k, v in message.items() if v is not None or k == "content"}
        role, content = message.get("role"), message.get("content")
        if role != expected and not (index == 0 and role == "system"):
            raise ValueError(f"Expected a {expected} message at turn {index + 1}.")
        allowed = {"role", "content"}
        if role == "assistant":
            allowed.update(("reasoning_content", "tool_calls"))
            if not isinstance(message.get("reasoning_content", ""), str):
                raise ValueError("reasoning_content must be text.")
        elif role == "tool":
            allowed.update(("tool_call_id", "name"))
        if message.keys() - allowed:
            raise ValueError("Unexpected message fields for this role.")
        calls = message.get("tool_calls", [])
        if not isinstance(calls, list):
            raise ValueError("tool_calls must be a list.")
        if isinstance(content, list) and content:
            message = dict(message, content=_content_parts(content, role, media))
        elif not _nonempty(content) and not (calls and content in (None, "")):
            raise ValueError("Each message needs nonempty content or tool calls.")
        if calls:
            for call in calls:
                _validate_tool(call)
                call_id = call.get("id")
                if call_id is not None and (not _nonempty(call_id) or call_id in pending):
                    raise ValueError("Tool call IDs must be unique strings.")
                pending.append(call_id)
        elif role == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in pending:
                raise ValueError("Tool response does not match an outstanding tool call.")
            pending.remove(call_id)
        expected = "tool" if pending else "assistant" if role in ("user", "tool") else "user"
        result["messages"].append(message)
    if messages[-1]["role"] != "assistant":
        raise ValueError("End each conversation with an assistant response.")
    for key, entries in media.items():
        if entries:
            if key in result:
                if (
                    any(x is not None for x in entries)
                    or not isinstance(result[key], list)
                    or len(entries) != len(result[key])
                ):
                    raise ValueError(f"Match each {key} entry to one placeholder or use inline paths alone.")
            else:
                result[key] = entries
    return result


def selected_file(root, filename):
    if filename is None or filename == "":
        return None
    if not isinstance(filename, str) or "\\" in filename or "\x00" in filename:
        raise ValueError("Use a relative dataset filename.")
    relative = Path(filename)
    if relative.is_absolute() or any(part.startswith(".") for part in relative.parts):
        raise ValueError("Choose a visible file under the dataset folder.")
    path = root / relative
    if path.suffix.lower() not in (".jsonl", ".json", ".csv", ".parquet") or not path.is_file() or path.resolve() != path:
        raise ValueError("Select a local JSONL, JSON, CSV or Parquet file without symbolic links.")
    return path


def record_files(root, filename=None):
    selected = selected_file(root, filename)
    if selected:
        yield selected
        return
    for path in sorted(root.rglob("*.jsonl")):
        if (
            path.is_file()
            and not path.is_symlink()
            and not any(part.startswith(".") for part in path.relative_to(root).parts)
        ):
            yield path


def _table_rows(path):
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        with pq.ParquetFile(path) as table:
            for batch in table.iter_batches(batch_size=256):
                for row in batch.to_pylist():
                    # Arrow represents omitted fields in a struct as nulls.
                    for field in ("questions", "targets"):
                        if isinstance(row.get(field), dict):
                            row[field] = {k: v for k, v in row[field].items() if v is not None}
                    yield row
    elif suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)
    else:
        with path.open("rb") as stream:
            try:
                events = ijson.parse(stream, use_float=True)
                if next(events, None) != ("", "start_array", None):
                    raise ValueError("A JSON dataset must contain an array of examples.")
                yield from ijson.items(events, "item")
            except ijson.JSONError as exc:
                raise ValueError("Invalid JSON array.") from exc


def record_lines(path, *, preview=False):
    """Yield line number, source offset and JSON bytes. Only JSONL has stable row offsets."""
    limit = 1024 * 1024
    if path.suffix.lower() == ".jsonl":
        with path.open("rb") as stream:
            offset = 0
            for number, line in enumerate(iter(lambda: stream.readline(limit + 1 if preview else -1), b""), 1):
                if preview and len(line) > limit:
                    raise ValueError("Preview supports lines up to 1 MiB.")
                yield number, offset, line
                offset += len(line)
        return
    try:
        for number, row in enumerate(_table_rows(path), 1):
            if not isinstance(row, dict):
                raise ValueError("Each row must be an object.")
            values = {k: v for k, v in row.items() if v is not None or k == "state"}
            line = json.dumps(values, ensure_ascii=False).encode() + b"\n"
            if preview and len(line) > limit:
                raise ValueError("Preview supports records up to 1 MiB.")
            yield number, None, line
    except (TypeError, csv.Error) as exc:
        raise ValueError("Use text columns and relative paths for local media.") from exc


def load_record_media(row):
    if row.get("images"):
        from simpletuner.helpers.image_manipulation.load import load_image

        row["images"] = [load_image(str(path)) for path in row["images"]]
    if row.get("videos"):
        row["videos"] = [str(path) for path in row["videos"]]
    return row


class RecordDataset:
    """Index rows by byte offset and fingerprint referenced assets for resume."""

    epoch_provider = None

    def __init__(self, config, *, model_source, revision, max_length):
        self.id = config["id"]
        self.root = root = Path(config["instance_data_dir"]).resolve()
        indexed = set()
        self.rows = []
        digest = hashlib.sha256(json.dumps([str(model_source), revision, max_length]).encode())
        self.kind = DatasetType(config["dataset_type"])
        digest.update(self.kind.value.encode())
        self._table = None
        for path in record_files(root, config.get("record_file")):
            digest.update(str(path.relative_to(root)).encode())
            for number, offset, line in record_lines(path):
                digest.update(line)
                if not line.strip():
                    continue
                try:
                    record = parse_record(line, kind=self.kind, root=root)
                    for asset in referenced_media(record):
                        if asset not in indexed:
                            with asset.open("rb") as media:
                                digest.update(hashlib.file_digest(media, "sha256").digest())
                            indexed.add(asset)
                except ValueError as exc:
                    raise ValueError(f"{path.name}:{number}: {exc}") from exc
                if offset is None:
                    if self._table is None:
                        self._table = tempfile.TemporaryFile()
                    offset = self._table.tell()
                    self._table.write(line)
                    self.rows.append((None, offset))
                else:
                    self.rows.append((path, offset))
        if not self.rows:
            raise ValueError(f"{self.kind.value.capitalize()} dataset {self.id} has no records.")
        self.revision = digest.hexdigest()

    def list_metadata_ids(self):
        return range(len(self))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, indices):
        records = []
        for index in indices:
            path, offset = self.rows[index]
            if path is None:
                self._table.seek(offset)
                line = self._table.readline()
            else:
                with path.open("rb") as stream:
                    stream.seek(offset)
                    line = stream.readline()
            row = parse_record(line, kind=self.kind, root=self.root)
            records.append(load_record_media(row))
        batch = {"dataset_type": self.kind, "data_backend_id": self.id, "records": records}
        if self.kind == DatasetType.DECISION:
            batch["targets"] = [record.pop("targets") for record in records]
        return batch

    def refresh_epoch_geometry(self, epoch, **kwargs):
        return False

    def close(self):
        if self._table is not None:
            self._table.close()
