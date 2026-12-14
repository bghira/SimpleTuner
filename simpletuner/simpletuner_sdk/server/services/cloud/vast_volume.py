"""Paths for a Vast deployment that opted into persistent training data."""

import hashlib
import json
from copy import deepcopy
from pathlib import PurePosixPath

from simpletuner.helpers.data_backend.cache_paths import default_text_embed_backend

VAST_MOUNT = PurePosixPath("/workspace")
VAST_DATA = VAST_MOUNT / "simpletuner-data"


def volume_worker_args() -> list[str]:
    """The 5.2 worker keeps expiring copies under its home directory. Link only that directory."""
    script = """
mountpoint -q "$1" || { echo "Missing Vast data volume" >&2; exit 1; }
copies="$HOME/.cache/simpletuner/worker-datasets"
for dir in "$2" "$2/worker-datasets" "$2/cache"; do
    if [ -L "$dir" ]; then echo "Unexpected link in Vast data volume" >&2; exit 1; fi
    mkdir -p -m 700 "$dir"
done
mkdir -p "$(dirname "$copies")"
if [ ! -e "$copies" ] && [ ! -L "$copies" ]; then ln -s "$2/worker-datasets" "$copies"; fi
if [ "$(readlink "$copies")" != "$2/worker-datasets" ]; then
    echo "Existing dataset cache is outside the Vast volume" >&2
    exit 1
fi
exec simpletuner worker
"""
    return ["sh", "-ec", script, "vast-worker", str(VAST_MOUNT), str(VAST_DATA)]


def _cache_path(root, path, default):
    if not path:
        return str(root / default)
    if (
        not isinstance(path, str)
        or path.startswith(("/", "~", "{", "$"))
        or "://" in path
        or ".." in PurePosixPath(path).parts
    ):
        return path
    return str(root / path)


def data_volume_id(worker, owner) -> int | None:
    rental = getattr(worker, "vast_rental", None) or {}
    if rental.get("volume_data") and worker.provider == "vast" and worker.user_id == owner:
        return rental.get("volume_id")
    return None


def volume_event(worker, event: dict, owner, environment: str) -> dict:
    """Map only this owner's managed launch or preflight copy. Other ranks share the original event."""
    datasets = event.get("dataloader")
    if not datasets or event.get("group_check") or not data_volume_id(worker, owner):
        return event

    config = dict(event["config"])
    for key in ("cache_dir", "cache_dir_text", "cache_dir_vae"):
        if "--" + key in config:
            config[key] = config.pop("--" + key)
    datasets = deepcopy(datasets)
    fingerprint = (event.get("dataset_copy") or {}).get("fingerprint")
    scope = json.dumps(
        [worker.worker_id, owner, environment, config.get("model_family"), config.get("model_flavour"), fingerprint]
    )
    root = VAST_DATA / "cache" / hashlib.sha256(scope.encode()).hexdigest()
    config["cache_dir"] = _cache_path(root, config.get("cache_dir"), "training")
    has_text = False
    for index, dataset in enumerate(datasets):
        if dataset.get("disabled") or dataset.get("disable"):
            continue
        kind = dataset.get("dataset_type") or "image"
        if kind == "text_embeds":
            has_text = True
        backend = dataset.get("type") or "local"
        if backend not in {"local", "csv", "huggingface", "webshart"}:
            continue
        slot = f"{index}-{hashlib.sha256(str(dataset.get('id')).encode()).hexdigest()[:16]}"
        if kind in {"text_embeds", "image_embeds", "conditioning_image_embeds", "distillation_cache"}:
            key = "cache_dir_text" if kind == "text_embeds" else "cache_dir_vae"
            path = dataset.get("cache_dir")
            if kind != "distillation_cache" and not path:
                path = config.get(key)
            dataset["cache_dir"] = _cache_path(root, path, f"{kind}/{slot}")
            continue
        if kind != "caption" and not (config.get("vae_cache_disable") or dataset.get("vae_cache_disable")):
            dataset["cache_dir_vae"] = _cache_path(root, dataset.get("cache_dir_vae"), f"vae/{slot}")
        for key in ("cache_dir_conditioning_image_embeds", "csv_cache_dir", "cache_dir"):
            if key in dataset:
                dataset[key] = _cache_path(root, dataset[key], f"{key}/{slot}")
        if backend in {"huggingface", "webshart"}:
            block = dataset.get(backend) or {}
            dataset[backend] = block
            if "cache_dir" in block or "cache_dir" not in dataset:
                block["cache_dir"] = _cache_path(root, block.get("cache_dir"), f"{backend}/{slot}")
            for key in ("metadata_cache_dir", "shard_cache_dir"):
                if key in block:
                    block[key] = _cache_path(root, block[key], f"{key}/{slot}")

    if not has_text:
        path = _cache_path(root, config.get("cache_dir_text"), "text")
        datasets.append(default_text_embed_backend(datasets, path, config.get("write_batch_size")))
    return {**event, "config": config, "dataloader": datasets}
