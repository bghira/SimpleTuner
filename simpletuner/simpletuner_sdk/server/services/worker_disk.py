"""Estimate peak per-worker disk use without loading models or moving training data."""

import asyncio
import logging
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from huggingface_hub import HfApi, constants, snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, LocalEntryNotFoundError, SafetensorsParsingError
from huggingface_hub.utils import HFValidationError
from safetensors import SafetensorError, safe_open

from simpletuner.helpers.disk_use_estimator import GB, DatasetSize, TrainingDiskUseEstimator
from simpletuner.helpers.models.registry import ModelRegistry
from simpletuner.helpers.webshart_disk import catalogue_key

from .configs_service import ConfigsService
from .webshart_disk import measure_webshart
from .worker_config import resolve_worker_config_snapshot
from .worker_dataset_copy import DatasetInventory

logger = logging.getLogger(__name__)
_HEADER_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="worker-disk")


def _hub_size(dataset, deadline):
    """Use public dataset viewer statistics only for the matching config and split."""
    hf = dataset.get("huggingface") or {}
    settings = {**hf, **dataset}
    repo = settings.get("dataset_name") or ""
    if (
        constants.HF_HUB_OFFLINE
        or constants.ENDPOINT != "https://huggingface.co"
        or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo)
        or settings.get("revision") not in (None, "", "main")
        or settings.get("data_files")
    ):
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    try:
        response = httpx.get("https://datasets-server.huggingface.co/size", params={"dataset": repo}, timeout=remaining)
        response.raise_for_status()
        data = response.json()
        if data.get("partial"):
            return None
        configs = data["size"]["configs"]
        name = settings.get("dataset_config") or (configs[0]["config"] if len(configs) == 1 else "default")
        for config in configs:
            if config["config"] != name:
                continue
            for split in data["size"]["splits"]:
                if split["config"] == name and split["split"] == (settings.get("split") or "train"):
                    # Non-streaming datasets can keep downloads and prepared Arrow files together.
                    return DatasetSize(
                        samples=int(split["num_rows"]),
                        source_bytes=int(config["num_bytes_original_files"]) + int(config["num_bytes_memory"]),
                        source_key=(repo, name),
                    )
    except (httpx.HTTPError, KeyError, ValueError, TypeError):
        return None
    return None


def _cached_shapes(paths):
    for path in paths:
        with safe_open(path, framework="np") as weights:
            for name in weights.keys():
                yield name, weights.get_slice(name).get_shape()


def _hub_shapes(api, repo, sha, paths, deadline):
    def header(path):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        return api.parse_safetensors_file_metadata(repo, path, revision=sha, timeout=remaining)

    for metadata in _HEADER_POOL.map(header, paths, timeout=deadline - time.monotonic()):
        for name, tensor in metadata.tensors.items():
            yield name, tensor.shape


def _model_metadata(estimator, token, model, parameters, notes):
    config = estimator.config
    family = config.get("model_family")
    repo = config.get("pretrained_model_name_or_path") or ConfigsService._resolve_pretrained_path(
        family, config.get("model_flavour")
    )
    revision = config.get("revision") or "main"
    if not repo or not re.fullmatch(r"[\w.-]+", revision) or ".." in revision:
        return model, parameters
    cls = ModelRegistry.get(family or "")
    folder = estimator.model_subfolder(cls)
    files = []
    try:
        snapshot = Path(snapshot_download(repo, revision=revision, local_files_only=True))
        files = list(snapshot.glob("*.safetensors")) + list(snapshot.glob("*/*.safetensors"))
    except LocalEntryNotFoundError:
        pass
    except HFValidationError:
        return model, parameters

    if files:
        component = [path for path in files if path.parent.name == folder]
        if component and not parameters:
            try:
                parameters = estimator.trainable_parameters(cls, _cached_shapes(component))
            except SafetensorError:
                notes.append("Cached weight headers could not be read.")
        if component or not folder:
            model = model or sum(path.stat().st_size for path in files) or None
            notes.append("Cached safetensors can include variants or omit components the worker will download.")
            return model, parameters

    if constants.HF_HUB_OFFLINE or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        return model, parameters
    api = HfApi(token=token or False)
    deadline = time.monotonic() + 6
    try:
        info = api.model_info(repo, revision=revision, files_metadata=True, timeout=3)
        weights = [f for f in info.siblings if f.rfilename.endswith(".safetensors") and f.rfilename.count("/") <= 1]
        if folder and any(f.rfilename.startswith(folder + "/") for f in weights):
            # Diffusers repositories can also publish a merged single-file model.
            weights = [f for f in weights if "/" in f.rfilename]
        if weights and not model and all(f.size for f in weights):
            model = sum(f.size for f in weights)
            notes.append(f"Hub estimate for {repo} includes all weight variants. External components need extra space.")
        if folder and not parameters:
            paths = [f.rfilename for f in weights if f.rfilename.startswith(folder + "/")]
            parameters = estimator.trainable_parameters(cls, _hub_shapes(api, repo, info.sha, paths, deadline))
    except GatedRepoError:
        notes.append("Check your Hugging Face login and access to the gated model to read its tensor shapes.")
    except (HfHubHTTPError, httpx.RequestError, TimeoutError, SafetensorsParsingError):
        notes.append("Could not finish reading Hugging Face metadata. Check access or enter the missing figures.")
    return model, parameters


class WorkerDiskEstimator:
    def __init__(self, config, config_dir, dataset_root, *, unrestricted=False):
        self.config, self.datasets = resolve_worker_config_snapshot(config, config_dir)
        self.estimator = TrainingDiskUseEstimator(self.config, self.datasets)
        self.root = dataset_root
        self.unrestricted = unrestricted

    def _dataset_sizes(self, inventory, notes):
        sizes = {
            int(index): DatasetSize(samples=inventory.media_counts.get(slot)) for index, slot in inventory.slots.items()
        }
        deadline = None
        catalogues = {}
        for index, dataset in self.estimator.media_datasets.items():
            if dataset.get("type") in ("huggingface", "webshart") and deadline is None:
                deadline = time.monotonic() + 3
            if dataset.get("type") == "webshart":
                key = catalogue_key(dataset, index)
                if key not in catalogues:
                    catalogues[key] = measure_webshart(dataset, self.root, self.unrestricted, deadline, notes)
                sizes[index] = catalogues[key]
            elif dataset.get("type") == "huggingface":
                sizes[index] = _hub_size(dataset, deadline)
        return sizes

    def _model(self, model_gb, trainable_millions, notes, hf_token):
        model = math.ceil(model_gb * GB) if model_gb else None
        parameters = math.ceil(trainable_millions * 10**6) if trainable_millions else None
        if not model or not parameters:
            model, parameters = _model_metadata(self.estimator.model, hf_token, model, parameters, notes)
        if not model:
            notes.append("Model download size unknown. Include the base model, VAE and encoders.")
        if not parameters:
            notes.append(
                "Checkpoint size excluded. Enter the trainable parameter count in millions for a complete estimate."
            )
        return model, parameters

    def estimate(self, *, model_gb=None, trainable_millions=None, extra_gb=0, hf_token=None, vast_images=()):
        inventory = DatasetInventory(self.datasets, self.root, unrestricted=self.unrestricted)
        plan = inventory.plan()
        notes = []
        model, parameters = self._model(model_gb, trainable_millions, notes, hf_token)
        container_gb = 0
        unknown_image = False
        if vast_images:
            from .cloud.vast_client import VAST_IMAGE_DISK_GB

            # Group launches share one per-worker recommendation. Reserve the largest image once.
            container_gb = max(VAST_IMAGE_DISK_GB.get(image, 0) for image in vast_images)
            unknown_image = any(image not in VAST_IMAGE_DISK_GB for image in vast_images)
            if unknown_image:
                notes.append("Unknown Vast image size. Allow extra disk for the unpacked container.")
        result = self.estimator.estimate(
            model_bytes=model,
            trainable_parameters=parameters,
            dataset_sizes=self._dataset_sizes(inventory, notes),
            transfer_bytes=plan["bytes"] if plan else None,
            extra_bytes=math.ceil(extra_gb * GB),
            container_bytes=container_gb * GB,
        )
        if plan:
            result["copy"].update(
                plan,
                datasets=[self.datasets[int(i)].get("id") or f"Dataset {int(i)+1}" for i in plan["slots"]],
            )
        result["notes"].extend(notes)
        return {
            **result,
            "cache_partial": result["cache_partial"] or unknown_image,
            "container_images": sorted(set(vast_images)),
            "local_directories": len(inventory.paths),
            "local_bytes": inventory.local_bytes,
            "local_complete": inventory.complete,
            "copy_error": inventory.error,
        }


async def estimate_disk(config, store, inputs, user):
    from ..routes.datasets import _dataset_browse_scope
    from .cloud.credential_resolver import get_credential_resolver

    directory, unrestricted = _dataset_browse_scope()

    def estimate():
        root = Path(directory).expanduser().resolve() if directory else None
        return WorkerDiskEstimator(config, store.config_dir, root, unrestricted=unrestricted).estimate(
            hf_token=token, **inputs
        )

    token = None
    if not inputs.get("model_gb") or not inputs.get("trainable_millions"):
        token = await get_credential_resolver().get_worker_hf_token(user.id)
    try:
        return await asyncio.to_thread(estimate)
    except (ValueError, OSError, TypeError, OverflowError) as exc:
        logger.info("Worker disk preview unavailable: %s", exc)
        return {"error": "Could not estimate disk usage. Check model and dataset settings."}


async def estimate_launch_disk(config, store, workers, user):
    from .cloud.vast_client import VAST_WORKER_IMAGE
    from .cloud.worker_costs import worker_costs

    rentals = [worker for worker in workers if worker.provider == "vast"]
    images = [(worker.vast_rental or {}).get("image") or VAST_WORKER_IMAGE for worker in rentals]
    disk = await estimate_disk(config, store, {"vast_images": images}, user)
    disk["allocations"] = []
    if not rentals or disk.get("error"):
        return disk

    costs = await worker_costs(rentals, user.id)
    for worker in rentals:
        cost = costs.get(worker.worker_id)
        gb = cost.disk_gb if cost else None
        reported = gb is not None
        if not reported:
            filters = (worker.vast_rental or {}).get("filters") or {}
            requested = str(filters.get("disk_gb") or worker.labels.get("vast_disk_gb", ""))
            gb = int(requested) if requested.isascii() and requested.isdecimal() else None
        disk["allocations"].append({"name": worker.name, "gb": gb, "reported": reported})

    qualifier = "at least " if disk["partial"] or disk["cache_partial"] else ""
    for space in (disk, disk.get("copy")):
        if space is None:
            continue
        for prefix in ("", "resume_"):
            required = space[prefix + "disk_gb"]
            staging = " when staging a checkpoint" if prefix else ""
            space[prefix + "warnings"] = [
                f"{row['name']} has {row['gb']:g} GB {'allocated' if row['reported'] else 'requested'}. "
                f"Estimated disk use is {qualifier}{required} GB per worker{staging}. Training may run out of disk space."
                for row in disk["allocations"]
                if row["gb"] is not None and row["gb"] < required
            ]
    return disk
