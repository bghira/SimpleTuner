"""Local JSONL records for multimodal training."""

import hashlib
import json
from pathlib import Path

from simpletuner.helpers.data_backend.dataset_types import DatasetType, parse_positive_train_batch_size
from simpletuner.helpers.training import audio_file_extensions, image_file_extensions, video_file_extensions

MEDIA_EXTENSIONS = {
    "images": image_file_extensions - video_file_extensions - audio_file_extensions,
    "videos": video_file_extensions,
}


RECORD_FAMILIES = {"qwen4": DatasetType.TEXT}
RECORD_TYPES = frozenset(RECORD_FAMILIES.values())


def validate_record_datasets(datasets, family):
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
            "Select the matching JSONL dataset for the model family. Include media in the records and disable separate media and caption datasets."
        )
    for dataset in records:
        validate_record_source(dataset)
    return True


def validate_record_source(dataset):
    root = dataset.get("instance_data_dir")
    if dataset.get("type", "local") != "local" or not isinstance(root, str) or not root.strip():
        raise ValueError(f"JSONL dataset {dataset.get('id')} requires a local instance_data_dir containing JSONL files.")
    if dataset.get("train_batch_size") not in (None, ""):
        parse_positive_train_batch_size(dataset["train_batch_size"], dataset.get("id"))
    if not isinstance(dataset.get("shuffle", True), bool):
        raise ValueError("Record shuffle must be a boolean.")
    if dataset.get("is_regularisation_data"):
        raise ValueError("Text datasets require supervised records.")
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
    record = json.loads(line)
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object.")
    if {"images", "videos", "media_kwargs"}.intersection(record):
        record.update(_resolve_media(record, root))
        _validate_media_kwargs(record)
    if kind != DatasetType.TEXT:
        raise ValueError(f"Unsupported record type: {kind}")
    return _parse_text(record)


def _parse_text(record):
    formats = {"text", "prompt", "messages"}.intersection(record)
    if len(formats) != 1 or ("completion" in record) != ("prompt" in record):
        raise ValueError("Supply text, a prompt and completion pair, or messages.")
    if "text" in record:
        if not isinstance(record["text"], str) or not record["text"].strip():
            raise ValueError("text must be a nonempty string.")
        if any(record.get(k) for k in MEDIA_EXTENSIONS):
            raise ValueError("Use messages or prompt and completion for visual examples.")
        return record
    if "prompt" in record:
        record["messages"] = [
            {"role": "user", "content": record.pop("prompt")},
            {"role": "assistant", "content": record.pop("completion")},
        ]
    messages = record["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list.")
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or set(message) - {"role", "content", "reasoning_content"}:
            raise ValueError("Each message needs a role and text content.")
        role, content = message.get("role"), message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Each message needs nonempty text content.")
        if "reasoning_content" in message and (role != "assistant" or not isinstance(message["reasoning_content"], str)):
            raise ValueError("Only assistant messages can include reasoning_content text.")
        if index == 0 and role == "system":
            continue
        expected = "assistant" if index and messages[index - 1]["role"] == "user" else "user"
        if role != expected:
            raise ValueError("After an optional system message, alternate user and assistant messages.")
    if messages[-1]["role"] != "assistant":
        raise ValueError("End each conversation with an assistant response.")
    return record


def record_files(root):
    for path in sorted(root.rglob("*.jsonl")):
        if (
            path.is_file()
            and not path.is_symlink()
            and not any(part.startswith(".") for part in path.relative_to(root).parts)
        ):
            yield path


class RecordDataset:
    """Index JSONL rows by byte offset and fingerprint referenced assets for resume."""

    epoch_provider = None

    def __init__(self, config, *, model_source, revision, max_length):
        self.id = config["id"]
        self.root = root = Path(config["instance_data_dir"]).resolve()
        indexed = set()
        self.rows = []
        digest = hashlib.sha256(json.dumps([str(model_source), revision, max_length]).encode())
        self.kind = DatasetType(config["dataset_type"])
        digest.update(self.kind.value.encode())
        for path in record_files(root):
            digest.update(str(path.relative_to(root)).encode())
            with path.open("rb") as stream:
                offset = 0
                for number, line in enumerate(stream, 1):
                    digest.update(line)
                    if line.strip():
                        try:
                            record = parse_record(line, kind=self.kind, root=root)
                            for asset in referenced_media(record):
                                if asset not in indexed:
                                    with asset.open("rb") as media:
                                        digest.update(hashlib.file_digest(media, "sha256").digest())
                                    indexed.add(asset)
                        except ValueError as exc:
                            raise ValueError(f"{path.name}:{number}: {exc}") from exc
                        self.rows.append((path, offset))
                    offset += len(line)
        if not self.rows:
            raise ValueError(f"JSONL dataset {self.id} has no JSONL records.")
        self.revision = digest.hexdigest()

    def list_metadata_ids(self):
        return range(len(self))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, indices):
        records = []
        for index in indices:
            path, offset = self.rows[index]
            with path.open("rb") as stream:
                stream.seek(offset)
                row = parse_record(stream.readline(), kind=self.kind, root=self.root)
            if row.get("images"):
                from simpletuner.helpers.image_manipulation.load import load_image

                row["images"] = [load_image(str(path)) for path in row["images"]]
            if row.get("videos"):
                row["videos"] = [str(path) for path in row["videos"]]
            records.append(row)
        return {"dataset_type": self.kind, "data_backend_id": self.id, "records": records}

    def refresh_epoch_geometry(self, epoch, **kwargs):
        return False

    def close(self):
        pass
