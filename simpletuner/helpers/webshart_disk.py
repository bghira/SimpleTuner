"""Translate Webshart's physical inventory into SimpleTuner's per-worker disk costs."""

import math
import re

from simpletuner.helpers.configuration.cli_utils import _is_truthy as enabled

GIB = 1024**3
# Sampled Parquet transform databases, including SQLite record overhead.
TRANSFORM_BYTES = 192


def _limit(gib):
    if not 0 <= float(gib) < math.inf:
        raise ValueError("Invalid cache limit")
    return math.ceil(float(gib) * GIB)


def _gib(size):
    return math.ceil(size * 1000 / GIB) / 1000


def _copies(path, ranks):
    if "{global_rank}" in path:
        return ranks
    group = re.search(r"\{rank_group:([1-9]\d*)\}", path)
    return math.ceil(ranks / int(group[1])) if group else 1


def _window_eligible(model, dataset, text):
    config = model.config
    return (
        dataset.get("dataset_type", "image") == "image"
        and any(enabled(text.get(key)) for key in ("text_cache_encode_only", "text_cache_ondemand"))
        and (
            getattr(model, "channels", None) == 0
            or any(enabled(dataset.get(key, config.get(key))) for key in ("vae_cache_disable", "vae_cache_ondemand"))
        )
        and (config.get("max_train_steps") or config.get("num_train_epochs"))
        and config.get("data_backend_sampling") != "auto-weighting"
        and not any(
            enabled(config.get(key))
            for key in ("allow_dataset_oversubscription", "validation_using_datasets", "enable_nsfw_check")
        )
        and not config.get("eval_dataset_id")
        and "aspect" not in str(config.get("skip_file_discovery", ""))
        and "aspect" not in str(dataset.get("skip_file_discovery", ""))
        and not any(
            dataset.get(key)
            for key in (
                "scan_for_errors",
                "conditioning_data",
                "s2v_datasets",
                "metadata_clone_source_id",
                "max_num_samples",
                "delete_unwanted_images",
            )
        )
        and not (dataset.get("crop") and dataset.get("crop_style") == "face")
    )


def cache_locations(dataset, index):
    """Use the same per-dataset directory defaults as WebshartDataBackend."""
    block = dataset.get("webshart") or {}
    if not isinstance(block, dict):
        raise ValueError("Expected Webshart settings")
    settings = {**dataset, **block}
    cache = settings.get("cache_dir") or f"cache/webshart/{dataset.get('id') or index}"
    return (
        settings.get("metadata_cache_dir") or f"{cache}/metadata_cache",
        settings.get("shard_cache_dir") or f"{cache}/shard_cache",
    )


def catalogue_key(dataset, index):
    metadata_dir, _ = cache_locations(dataset, index)
    block = dataset.get("webshart") or {}
    return (
        metadata_dir,
        *(dataset.get(key) or block.get(key) for key in ("source", "metadata", "subfolder")),
        *(block.get(key) for key in ("format", "manifest", "revision", "metadata_revision")),
        dataset.get("aws_endpoint_url"),
        dataset.get("aws_region_name"),
    )


def estimate_webshart(model, dataset, text, measurement):
    """Return configured budgets and two alternatives for a fresh shard-local run."""
    block = dataset.get("webshart") or {}
    if not isinstance(block, dict):
        raise ValueError("Expected Webshart settings")
    settings = {**dataset, **block}
    config = model.config
    ranks = int(config.get("num_processes") or 1)
    batch = int(dataset.get("train_batch_size") or config.get("train_batch_size") or 1)
    cache = settings.get("cache_dir") or ""
    shard_copies = (
        ranks if block.get("shuffle_seed") is not None else _copies(settings.get("shard_cache_dir") or cache, ranks)
    )
    index_copies = _copies(cache, ranks)
    catalogue_copies = _copies(settings.get("metadata_cache_dir") or cache, ranks)
    shards = _limit(settings.get("shard_cache_gb", 25)) if not (measurement and measurement.local_shards) else 0
    repacked = _limit(settings.get("repacked_cache_gb", 0))
    budgets = shard_copies * (shards + repacked)
    inventory = measurement.webshart if measurement else None
    if inventory is None:
        return budgets, None

    transforms = (
        block.get("format") == "parquet"
        and dataset.get("dataset_type") != "video"
        and not (dataset.get("crop") and dataset.get("crop_style") == "face")
    )
    policy = block.get("sampling_policy")
    local = policy in ("shard_local", "rank_shard_local")
    fixed = policy == "rank_shard_local" or block.get("shuffle_seed") is not None
    online = bool(_window_eligible(model, dataset, text))
    buckets = len(dataset.get("crop_aspect_buckets") or []) or 16
    # Membership JSON and the SQLite geometry table and unique index each store a sample reference.
    membership = 3 * (inventory.path_bytes + 42) + 80
    catalogue = inventory.catalogue_bytes + inventory.companion_bytes
    remote = not measurement.local_shards

    def profile(options, budget, indexed):
        limit = options.get("transform_cache_gb")
        # Even online preparation retains every transform encountered unless capped.
        plan = inventory.plan_disk_use(
            batch,
            ranks=ranks,
            buckets=buckets,
            full_index=True,
            membership_bytes_per_row=membership if indexed else 0,
            transform_bytes_per_row=TRANSFORM_BYTES if transforms else 0,
            transform_limit_bytes=_limit(limit) if limit is not None else None,
            remote=remote and bool(budget),
            parallel_downloads=int(options.get("parallel_downloads", 4)),
        )
        index = catalogue * catalogue_copies + (plan.index_bytes - catalogue) * index_copies
        downloads = plan.download_bytes * shard_copies
        return dict(
            index_bytes=index, download_bytes=downloads, peak_bytes=index + downloads + budget, indexed=bool(indexed)
        )

    def suggestion(full):
        plan = inventory.plan_disk_use(
            batch,
            ranks=ranks,
            buckets=buckets,
            full_index=full,
            window_shards=1 if fixed else None,
            transform_bytes_per_row=TRANSFORM_BYTES if transforms else 0,
            remote=remote,
        )
        options = dict(
            sampling_policy=policy if local else "shard_local",
            window_shards=plan.window_shards,
            materialize_index=full,
            shard_cache_gb=_gib(plan.shard_cache_bytes),
            parallel_downloads=plan.parallel_downloads,
        )
        if transforms:
            options["transform_cache_gb"] = None if full else _gib(plan.transform_cache_bytes)
        if repacked and not full:
            options["repacked_cache_gb"] = 0
        budget = (_limit(options["shard_cache_gb"]) + (repacked if full else 0)) * shard_copies
        return dict(**profile(options, budget, full or not online), settings=options)

    return budgets, dict(
        id=dataset.get("id", "Webshart"),
        samples=inventory.rows,
        batch_size=batch,
        ranks=ranks,
        buckets=buckets,
        shard_copies=shard_copies,
        catalogue_bytes=catalogue * catalogue_copies,
        current=profile(settings, budgets, not online or not local or block.get("materialize_index")),
        minimum=suggestion(False),
        full=suggestion(True),
        incomplete_tar=block.get("format", "tar") == "tar" and not inventory.companion_bytes,
        geometry_unmeasured=not transforms,
    )
