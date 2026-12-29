import json
import logging
import os
import random
import shutil
import sqlite3
import subprocess
import tempfile
import time
from collections import OrderedDict, defaultdict, deque
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext
from copy import copy, deepcopy
from dataclasses import replace
from functools import partial
from hashlib import file_digest, sha256
from itertools import batched, chain, cycle, islice
from math import ceil
from pathlib import Path
from queue import SimpleQueue
from threading import Event
from types import SimpleNamespace
from typing import Any, Dict, List, NamedTuple, Optional
from uuid import uuid4

import ijson
from filelock import FileLock
from tqdm import tqdm

from simpletuner.helpers.configuration.sanitization import make_public_config_serializable
from simpletuner.helpers.data_backend.dataset_runtime import DatasetRuntime
from simpletuner.helpers.data_backend.dataset_types import DatasetType
from simpletuner.helpers.data_backend.webshart import CaptionValue, WebshartDataBackend
from simpletuner.helpers.image_manipulation.pixel_grid import PixelAnalysis
from simpletuner.helpers.image_manipulation.training_sample import TrainingSample
from simpletuner.helpers.metadata.backends.base import MetadataBackend, get_cp_aware_dp_info
from simpletuner.helpers.metadata.backends.webshart_epoch import (
    EpochSpec,
    PublishedShardWindows,
    ShardLocalBatches,
    WebshartEpoch,
    WindowedWebshartEpoch,
    default_window_shards,
    rank_owned_batches,
    seeded_published_batches,
)
from simpletuner.helpers.metadata.backends.webshart_exclusions import (
    collect_exclusions,
    exclusion_path,
    load_window_exclusions,
    retain_source_exclusions,
    window_exclusion_db,
)
from simpletuner.helpers.metadata.backends.webshart_geometry import (
    _read_index,
    accepted_geometry_predicate,
    geometry_lookup,
    link_snapshot,
    open_geometry,
    read_snapshot,
    snapshot_path,
    stage_geometry,
)
from simpletuner.helpers.metadata.backends.webshart_membership import (
    IndexedValidationCursor,
    MembershipPages,
    publish_indexed_membership,
)
from simpletuner.helpers.metadata.backends.webshart_transforms import (
    PreparationGeometry,
    WebshartTransforms,
    prepared_fields,
    recrop_record,
)
from simpletuner.helpers.metadata.backends.webshart_window_cache import pinned_tar, prepared_shard
from simpletuner.helpers.metadata.preparation import (
    DatasetDescription,
    DatasetReadView,
    PreparationView,
    ValidationCursor,
    bucket_groups_from_events,
)
from simpletuner.helpers.multiaspect.image import ImageGeometry, MultiaspectImage
from simpletuner.helpers.prompts import CaptionNotFoundError
from simpletuner.helpers.training import video_file_extensions
from simpletuner.helpers.training.multi_process import should_log

logger = logging.getLogger("WebshartMetadataBackend")
if should_log():
    logger.setLevel(os.environ.get("SIMPLETUNER_LOG_LEVEL", "INFO"))
else:
    logger.setLevel("ERROR")


def _empty_filtering_statistics():
    return {
        "total_processed": 0,
        "skipped": {
            "already_exists": 0,
            "metadata_missing": 0,
            "caption_missing": 0,
            "fraction_filter": 0,
            "too_small": 0,
            "error": 0,
        },
    }


class _TrainingWindow(NamedTuple):
    partition: int
    revision: str
    buckets: dict[str, list[str]]
    records: dict[str, dict]
    captions: dict[str, CaptionValue]
    pins: dict[int, str]
    excluded: set[str]


class WebshartMetadataBackend(MetadataBackend):
    native_policy = None
    exclude_uniform_images = False
    epoch_recrop_version = 1
    maximum_canvas_size = None
    on_demand_pair_id: str | None = None
    collect_exclusions = collect_exclusions
    _window_cache: _TrainingWindow | None = None

    def __init__(
        self,
        id: str,
        instance_data_dir: str,
        cache_file: str,
        metadata_file: str,
        data_backend: WebshartDataBackend,
        accelerator,
        batch_size: int,
        resolution: float,
        resolution_type: str,
        delete_problematic_images: bool = False,
        delete_unwanted_images: bool = False,
        metadata_update_interval: int = 3600,
        minimum_image_size: int = None,
        minimum_aspect_ratio: int = None,
        maximum_aspect_ratio: int = None,
        num_frames: int = None,
        minimum_num_frames: int = None,
        maximum_num_frames: int = None,
        cache_file_suffix: str = None,
        repeats: int = 0,
        dataset_config: dict | None = None,
        runtime_args=None,
        max_num_samples: int = None,
        preparation_only: bool = False,
        maximum_canvas_size: int | None = None,
    ):
        self._recent_windows = OrderedDict()
        if not isinstance(data_backend, WebshartDataBackend):
            raise ValueError("WebshartMetadataBackend requires WebshartDataBackend")
        if data_backend.format == "parquet":
            fingerprint = data_backend.dataset.fingerprint[:16]
            cache_file = f"{cache_file}_source_{fingerprint}"
            metadata_file = f"{metadata_file}_source_{fingerprint}"
        if data_backend.caption_key is not None:
            caption_digest = sha256(json.dumps(data_backend.caption_key).encode("utf-8")).hexdigest()[:16]
            cache_file = f"{cache_file}_captions_{caption_digest}"
            metadata_file = f"{metadata_file}_captions_{caption_digest}"
        super().__init__(
            id=id,
            instance_data_dir=instance_data_dir,
            cache_file=cache_file,
            metadata_file=metadata_file,
            data_backend=data_backend,
            accelerator=accelerator,
            batch_size=batch_size,
            resolution=resolution,
            resolution_type=resolution_type,
            delete_problematic_images=delete_problematic_images,
            delete_unwanted_images=delete_unwanted_images,
            metadata_update_interval=metadata_update_interval,
            minimum_image_size=minimum_image_size,
            minimum_aspect_ratio=minimum_aspect_ratio,
            maximum_aspect_ratio=maximum_aspect_ratio,
            maximum_num_frames=maximum_num_frames,
            minimum_num_frames=minimum_num_frames,
            num_frames=num_frames,
            dataset_config=dataset_config,
            runtime_args=runtime_args,
            cache_file_suffix=cache_file_suffix,
            repeats=repeats,
            max_num_samples=max_num_samples,
            load_cache_on_init=False,
        )
        if self.dataset_type not in {DatasetType.IMAGE, DatasetType.VIDEO, DatasetType.CONDITIONING, DatasetType.EVAL}:
            raise ValueError("WebshartMetadataBackend supports image, video, conditioning, and eval datasets only.")

        self._row_filter_kwargs = {}
        if self.dataset_filter and self.dataset_filter.parquet_options:
            filter_class = getattr(data_backend.webshart, "ParquetRowFilter", None)
            if filter_class is None:
                raise ImportError("Install a Webshart build with ParquetRowFilter to filter scores or captions.")
            self._row_filter_kwargs["row_filter"] = filter_class(**self.dataset_filter.parquet_options)
        if self.dataset_filter and (self.dataset_filter.fraction_limits or self._row_filter_kwargs):
            digest = sha256(json.dumps(self.dataset_filter.config, sort_keys=True).encode()).hexdigest()[:16]
            self.cache_file = self.cache_file.with_stem(f"{self.cache_file.stem}_filter_{digest}")
            self.metadata_file = self.metadata_file.with_stem(f"{self.metadata_file.stem}_filter_{digest}")

        self._geometry_digest = None
        self.maximum_canvas_size = maximum_canvas_size
        settings = self.dataset_config.get("webshart") or {}
        self.native_policy = settings.get("sampling_policy")
        self.window_shards = settings.get("window_shards") or default_window_shards(
            self.native_policy, data_backend.shuffle_seed
        )
        self._artifact_models = {}
        self._snapshot = None
        self._accepted_geometry = None
        self._published = None
        self._schedule_padding = None
        self._stored_geometry_digest = None
        self._transforms = None
        self._writing_transforms = None
        self.exclude_uniform_images = self.dataset_config.get("exclude_uniform_images", False)
        self._window_recipe = None
        self._window_epoch_rows = None
        self._window_revision = None
        self._window_transforms = None
        if self.native_policy and self.data_backend.format == "parquet":
            self.reload_cache(set_config=not preparation_only)
        else:
            context = accelerator.main_process_first() if hasattr(accelerator, "main_process_first") else nullcontext()
            with context:
                if self.native_policy or not preparation_only:
                    self.reload_cache(set_config=not preparation_only)
            if hasattr(accelerator, "wait_for_everyone"):
                accelerator.wait_for_everyone()

    def _bucketed_sample_ids(self) -> list[str]:
        sample_ids = []
        seen = set()
        for bucket in self.aspect_ratio_bucket_indices.values():
            for sample_path in bucket:
                sample_path = str(sample_path)
                if sample_path in seen:
                    continue
                sample_ids.append(sample_path)
                seen.add(sample_path)
        return sample_ids

    def _sync_image_files_with_buckets(self) -> None:
        sample_ids = self._bucketed_sample_ids()
        if not sample_ids:
            return
        self.data_backend.source_files.publish([("", [], sample_ids)])

    @property
    def caption_projection_strategy(self):
        window = self._window_cache
        return "webshart" if window is not None and window.captions else None

    def read_caption_batch(self, refs):
        """Read captions from the open training window, projecting any other refs."""
        window = self._window_cache
        if window is None or not window.captions:
            return self.data_backend.read_caption_batch(refs)

        refs = [self.data_backend.normalize_sample_id(ref) for ref in refs]
        captions = window.captions
        if (
            self._window_recipe is not None
            and self.data_backend.format == "tar"
            and self.data_backend.caption_key is not None
        ):
            owners = defaultdict(list)
            for ref in refs:
                if ref not in captions:
                    shard = self.data_backend.shard_of(ref)
                    if pinned_tar(self._tar_paths[shard]):
                        owners[shard // self.window_shards].append(ref)
            if owners:
                captions = {ref: captions[ref] for ref in refs if ref in captions}
                for owner, members in owners.items():
                    prepared = self._open_training_partition(owner).captions
                    captions.update((ref, prepared[ref]) for ref in members if ref in prepared)
        missing = [ref for ref in refs if ref not in captions]
        projected = iter(self.data_backend.read_caption_batch(missing) if missing else ())
        return [deepcopy(captions[ref]) if ref in captions else next(projected) for ref in refs]

    def caption_cache_entry(self, index: str) -> Optional[CaptionValue]:
        ref = self.data_backend.normalize_sample_id(index)
        window = self._window_cache
        if window is not None and ref in window.captions:
            return deepcopy(window.captions[ref])
        return self.data_backend.get_caption(ref)

    def reload_cache(self, set_config: bool = True):
        if self.native_policy:
            self.close()
            self._published = None
            if self.data_backend.exists(self.cache_file):
                with self._open_membership() as source:
                    pages = MembershipPages.open(source)
                    if pages is not None and pages.header.get("geometry_sha256"):
                        self._published = pages.header
                        self._geometry_digest = pages.header["geometry_sha256"]
                        if pages.header.get("source_pins"):
                            with ExitStack() as stack:
                                self._lookup = self._open_geometry(stack, self._published, self._geometry_digest)
                                if settings := pages.header.get("transform_cache_recipe"):
                                    self._transforms = stack.enter_context(
                                        closing(self._open_transforms(settings, self._lookup.shard_revision))
                                    )
                                self.data_backend.dataset.bind_source_revisions(self._lookup.shard_revision)
                                self._snapshot = stack.pop_all()
                        self.filtering_statistics = pages.header.get("filtering_statistics")
                        if set_config:
                            self.config = pages.header.get("config", {})
            return
        if self.data_backend.exists(self.cache_file):
            try:
                cache_data = json.loads(self.data_backend.read(self.cache_file))
            except Exception as exc:
                logger.warning("Error loading webshart aspect bucket cache, creating new one: %s", exc)
                cache_data = {}
            self._stored_geometry_digest = (
                cache_data.get("geometry_sha256") if cache_data.get("geometry_format") == "sqlite-v1" else None
            )
            self.aspect_ratio_bucket_indices = cache_data.get("aspect_ratio_bucket_indices", {})
            self._sync_image_files_with_buckets()
            if set_config:
                self.config = cache_data.get("config", {})
            self.filtering_statistics = cache_data.get("filtering_statistics")
        else:
            logger.debug("No webshart cache file found, starting fresh.")
        self.load_image_metadata()

    def close(self):
        if self._window_transforms is not None:
            self._window_transforms.close()
            self._window_transforms = None
        self._window_recipe = self._window_revision = self._window_cache = self._tar_catalogue = self._tar_paths = None
        self._recent_windows = OrderedDict()
        self._accepted_geometry = None
        self._transforms = None
        if self._snapshot is not None:
            if self._published.get("source_pins"):
                self.data_backend.dataset.bind_source_revisions(None)
            self._snapshot.close()
            self._snapshot = None

    def _open_membership(self):
        if not self.data_backend.exists(self.cache_file):
            raise ValueError("No accepted samples in dataset metadata; scan the dataset before preparing text embeddings.")
        return self.data_backend.open_file(self.cache_file, "rb")

    @property
    def membership_path(self):
        return self.data_backend._cache_path(self.cache_file)

    def describe(self, spec=None):
        if self._window_recipe is not None:
            return DatasetDescription(**self._source_description(), view_revision=self._window_revision)
        if self.data_backend.exists(self.cache_file):
            with self._open_membership() as source:
                pages = MembershipPages.open(source)
                if pages is not None:
                    return self._describe_pages(pages, spec)
        return DatasetDescription(**self._source_description())

    def _describe_pages(self, pages, spec):
        if spec is None:
            return pages.describe()
        self._check_publication(pages)
        if spec.policy == "rank_shard_local":
            batches = rank_owned_batches(pages, spec, self.data_backend.shard_of)
        elif spec.shuffle_seed is not None:
            batches = seeded_published_batches(pages, spec, self.data_backend.shard_of)
        else:
            return pages.describe(spec)
        return replace(pages.describe(), batches=batches, scheduled_occurrences=batches * spec.batch_size * spec.dp_size)

    @property
    def view_revision(self):
        return self._window_revision or (self._published["view_revision"] if self._published else None)

    def read_page(self, *, bucket=None, offset=0, limit=50):
        with self._open_membership() as source:
            pages = MembershipPages.open(source)
            if self.native_policy:
                self._check_publication(pages)
            if pages is not None:
                return pages.read_page(bucket, offset, limit)
        return super().read_page(bucket=bucket, offset=offset, limit=limit)

    @property
    def epoch_provider(self):
        return self if self.native_policy else None

    @property
    def requires_complete_preparation(self):
        return self.native_policy is not None

    def refresh_epoch_geometry(self, epoch, *, rebuild_random_aspect, gradient_accumulation_steps, apply_padding):
        if self.native_policy:
            return False
        return super().refresh_epoch_geometry(
            epoch,
            rebuild_random_aspect=rebuild_random_aspect,
            gradient_accumulation_steps=gradient_accumulation_steps,
            apply_padding=apply_padding,
        )

    @property
    def recrops_lazily(self):
        config = self.active_dataset_config
        return (
            bool(self.native_policy)
            and config.get("vae_cache_clear_each_epoch") is True
            and config.get("crop")
            and config.get("crop_style", "random") == "random"
            and config.get("crop_aspect") != "random"
            and self.dataset_type is DatasetType.IMAGE
            and self.data_backend.format == "parquet"
            and not config.get("conditioning_data")
        )

    def epoch_spec(self, epoch, batch_size, *, occurrence_revision=None):
        args = self.runtime_args
        dp_size, dp_rank, cp_size = get_cp_aware_dp_info(self.accelerator)
        parallel = getattr(self.accelerator, "parallelism_config", None)
        topology = (
            self.accelerator.num_processes,
            cp_size,
            str(getattr(self.accelerator, "distributed_type", "NO")),
            *(getattr(parallel, name, 1) for name in ("dp_replicate_size", "dp_shard_size", "tp_size")),
        )
        sampling_order = "shuffled"
        if self.native_policy in ("shard_local", "rank_shard_local"):
            sampling_order = (self.active_dataset_config.get("webshart") or {}).get("sampling_order") or "sequential"
        return EpochSpec(
            self.id,
            self.native_policy,
            int(args.seed or 0),
            epoch,
            batch_size,
            dp_size,
            dp_rank,
            args.gradient_accumulation_steps,
            self.repeats,
            self._window_epoch_rows is None
            and (
                self._schedule_padding
                if self._schedule_padding is not None
                else (not args.max_train_steps or args.allow_dataset_oversubscription)
            ),
            topology,
            occurrence_revision=occurrence_revision,
            sampling_order=sampling_order,
            shuffle_seed=self.data_backend.shuffle_seed,
            pass_seed_stride=getattr(args, "native_pass_seed_stride", 1),
        )

    def _check_publication(self, pages):
        if pages is None or self._published is None:
            raise ValueError("Scan this Webshart dataset with a native sampling policy to publish its prepared geometry.")
        if pages.header["view_revision"] != self._published["view_revision"]:
            raise ValueError("Webshart membership changed since the prepared geometry was opened. Reload the dataset.")

    def scan_dataset_cache(self, dataset, cache_behavior):
        if not self.native_policy:
            super().scan_dataset_cache(dataset, cache_behavior)
            return
        if dataset.vae_cache is None:
            return
        if cache_behavior != "recreate":
            raise ValueError("Native Webshart cache scans require vae_cache_scan_behaviour='recreate'.")
        dataset.vae_cache.remove_inconsistent_prepared_latents(dataset)

    def iter_preparation_batches(self, worker, workers, batch_size):
        if not self.native_policy:
            yield from super().iter_preparation_batches(worker, workers, batch_size)
            return
        with self._open_membership() as stream:
            pages = MembershipPages.open(stream)
            self._check_publication(pages)
            for bucket, refs in pages.partition_groups(worker, workers):
                for batch in batched(refs, batch_size):
                    yield bucket, batch

    def prepare_for_training(self, request):
        args = self.runtime_args
        config = self.active_dataset_config
        if not (
            self.native_policy in ("shard_local", "rank_shard_local")
            and self.dataset_type is DatasetType.IMAGE
            and self._published is None
            and not (config.get("webshart") or {}).get("materialize_index")
            and request.online_text
            and request.ondemand_latents
            and not request.requires_complete_view
            and (args.max_train_steps or getattr(args, "num_train_epochs", 0))
            and not getattr(args, "allow_dataset_oversubscription", False)
            and getattr(args, "data_backend_sampling", "uniform") != "auto-weighting"
            and self.max_num_samples is None
            and not (config.get("crop") and config.get("crop_style") == "face")
            and not self.delete_unwanted_images
        ):
            return False

        epoch_rows = None
        if not args.max_train_steps or getattr(args, "strict_epoch_limit", False):
            epoch_rows = getattr(self.data_backend.dataset, "physical_row_count", None)
            if epoch_rows is None:
                return False

        recipe = self._geometry_recipe(config)
        settings = recipe.cache_settings()
        if self.data_backend.format == "tar":
            locations = self.data_backend.dataset.shard_locations()
            self._tar_catalogue = sha256(json.dumps(locations).encode()).hexdigest()
            # A location lookup must not borrow the Rust dataset mutably during worker telemetry.
            self._tar_paths = tuple(path for path, _ in locations)
        source = self._source_description()["source_revision"]
        caption = DatasetRuntime.caption_config(config, args)
        self._window_require_captions = caption["caption_strategy"] == "webshart" and caption["use_captions"]
        rules = {
            "source": source,
            "recipe": settings,
            "window_shards": self.window_shards,
            "minimum_image_size": self.minimum_image_size,
            "minimum_aspect_ratio": self.minimum_aspect_ratio,
            "maximum_aspect_ratio": self.maximum_aspect_ratio,
            "require_captions": self._window_require_captions,
            "caption_key": self.data_backend.caption_key,
            "filter": self.dataset_filter.config if self.dataset_filter is not None else None,
        }
        if self.data_backend.format == "parquet":
            self._window_transforms = self._open_transforms(settings, self.data_backend.dataset.source_revision_for_shard)
        self._window_revision = sha256(
            json.dumps(make_public_config_serializable(rules), sort_keys=True).encode()
        ).hexdigest()
        self._window_recipe = recipe
        self._window_epoch_rows = epoch_rows
        logger.info("(id=%s) Preparing Webshart geometry as training opens shard windows.", self.id)
        return True

    @property
    def training_count_is_exact(self):
        return self._window_recipe is None

    def _window_shard_revision(self, index):
        if self.data_backend.format == "parquet":
            return self.data_backend.dataset.source_revision_for_shard(index)
        for attempt in range(3):
            try:
                metadata = self.data_backend.loader.get_metadata(index)
                break
            except Exception as exc:
                if attempt == 2 or not str(exc).startswith("HTTP request error: error sending request for url ("):
                    raise
                delay = 0.5 * 2**attempt
                logger.warning("Transport error reading Webshart shard %d metadata; retrying in %.1fs", index, delay)
                time.sleep(delay)
        return sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def _training_window_rows(self, indices, pins, captions):
        backend = self.data_backend

        def scan(shard_indices, stats, selected):
            return self._scan_rows(
                (),
                stats,
                self._window_require_captions,
                None,
                recipe=self._window_recipe,
                shard_indices=shard_indices,
                transforms=self._window_transforms,
                window_captions=selected if self._window_require_captions else None,
            )

        if backend.format != "tar" or backend.caption_key is None:
            yield from scan(indices, _empty_filtering_statistics(), captions)
            return
        for index, pin in zip(indices, pins, strict=True):
            url = self._tar_paths[index]
            if not pinned_tar(url):
                yield from scan([index], _empty_filtering_statistics(), captions)
                continue

            def build():
                entries = backend.get_shard_metadata(index)
                needs_payload = any(m.get("json_path") and m.get("json_metadata") is None for m in entries.values())
                lease = None
                if needs_payload and backend.shard_cache_dir:
                    size = backend.shard_size(index)
                    if 0 < size <= backend.shard_cache_gb * 1024**3:
                        lease = backend.dataset._prefill_acquire(index)
                try:
                    stats = _empty_filtering_statistics()
                    selected = {}
                    rows = list(scan([index], stats, selected))
                    return rows, selected, not stats["skipped"]["error"]
                finally:
                    del lease

            rows, selected = prepared_shard(
                Path(backend.metadata_cache_dir) / "prepared-windows-v1",
                (self.id, self._window_revision, index, pin, url),
                build,
                geometry_slot=(self.id, index),
            )
            captions.update(selected)
            for bucket, ref, record in rows:
                for field in ("original_size", "target_size", "intermediary_size", "crop_coordinates"):
                    if field in record:
                        record[field] = tuple(record[field])
                yield bucket, ref, record

    def _open_training_partition(self, partition):
        window = self._recent_windows.get(partition)
        if window is not None:
            self._recent_windows.move_to_end(partition)
            self._window_cache = window
            return window
        start = self.window_shards * partition
        indices = range(start, min(start + self.window_shards, self.data_backend.num_shards()))
        pins = [self._window_shard_revision(shard) for shard in indices]
        records, buckets, captions = {}, defaultdict(list), {}
        rows = self._training_window_rows(indices, pins, captions)
        for bucket, ref, record in rows:
            if self._allows_native_aspect(bucket, self._window_recipe):
                buckets[bucket].append(ref)
                records[ref] = record
            else:
                captions.pop(ref, None)
        if self._window_transforms is not None:
            self._window_transforms.flush()
        revision = sha256(json.dumps([pins, buckets], sort_keys=True).encode()).hexdigest()
        shard_pins = dict(zip(indices, pins, strict=True))
        excluded = (
            load_window_exclusions(
                self.window_exclusions_path,
                shard_pins,
                uniform=self.exclude_uniform_images,
                decode=self.delete_problematic_images,
            )
            if self.delete_problematic_images or self.exclude_uniform_images
            else set()
        )
        window = _TrainingWindow(partition, revision, buckets, records, captions, shard_pins, excluded)
        self._recent_windows[partition] = window
        if len(self._recent_windows) > 2:
            self._recent_windows.popitem(last=False)
        self._window_cache = window
        return window

    @property
    def window_exclusions_path(self):
        return self.membership_path.with_suffix(".runtime-exclusions.sqlite")

    def _uniform_refs(self, refs, images):
        if not self.exclude_uniform_images:
            return set()
        available = [ref for ref in refs if ref in images]
        flags = PixelAnalysis.uniform_flags(images[ref] for ref in available)
        return {ref for ref, uniform in zip(available, flags, strict=True) if uniform}

    def read_window_batch(self, partition, bucket, refs):
        """Replace undecodable occurrences before resolving their captions and conditioning."""
        return self._read_window_batch(self._open_training_partition(partition), bucket, refs)

    def _read_window_batch(self, window, bucket, refs, *, initial=None):
        images = {}
        options = {"cache_payload": False} if initial is not None else {}

        def read(candidates, decoded=None):
            requested = [ref for ref in dict.fromkeys(candidates) if ref not in window.excluded]
            if not requested:
                return
            if decoded is None:
                paths, pixels = self.data_backend.read_image_batch(requested, **options)
                images.update(zip(paths, pixels, strict=True))
            else:
                images.update((ref, decoded[ref]) for ref in requested if ref in decoded)
            missing = {ref for ref in requested if ref not in images}
            uniform = self._uniform_refs(requested, images)
            if missing or uniform:
                with window_exclusion_db(self.window_exclusions_path) as db:
                    for ref in missing | uniform:
                        shard = self.data_backend.shard_of(ref)
                        reason = "uniform_color" if ref in uniform else "decode"
                        db.execute(
                            "INSERT OR IGNORE INTO exclusions VALUES (?,?,?,?)", (shard, window.pins[shard], ref, reason)
                        )
                        images.pop(ref, None)
                window.excluded.update(missing | uniform)
                if missing:
                    logger.warning("(id=%s) Excluded unreadable Webshart rows: %s", self.id, missing)
                if uniform:
                    logger.debug("(id=%s) Excluded %d uniform-color images.", self.id, len(uniform))

        read(refs, initial)
        vacancies = sum(ref not in images for ref in refs)
        if vacancies:
            members = window.buckets[bucket]
            if self.native_policy != "rank_shard_local" and self.data_backend.shuffle_seed is not None:
                size, rank, _ = get_cp_aware_dp_info(self.accelerator)
                members = members[rank::size]
            start = members.index(refs[-1]) + 1
            ordered = chain(islice(members, start, None), islice(members, start))
            candidates = (ref for ref in ordered if ref not in window.excluded and ref not in images)
            replacements = []
            while len(replacements) < vacancies:
                group = list(islice(candidates, vacancies - len(replacements)))
                if not group:
                    break
                read(group)
                replacements.extend(ref for ref in group if ref in images)
            if not images:
                return [], {}
            pads = chain(replacements, cycle(images))
            refs = [ref if ref in images else next(pads) for ref in refs]
        return refs, images

    def read_paired_batch(self, cursor, bucket, refs, reference=None):
        """Keep replacements on the same rank and resolve any reference after filtering targets."""
        target = self.data_backend
        source = reference.data_backend if reference is not None else None
        if source is None:
            path = self.membership_path.with_suffix(".uniform.sqlite")
        else:
            scope = sha256(json.dumps([target.columns, source.columns], sort_keys=True).encode()).hexdigest()[:16]
            path = self.membership_path.with_suffix(f".pairs-{scope}.sqlite")

        def decode(candidates):
            shards = {target.shard_of(ref) for ref in candidates}
            pins = {
                shard: target.dataset.source_revision_for_shard(shard) if source is not None else cursor.view
                for shard in shards
            }
            excluded = load_window_exclusions(path, pins, uniform=self.exclude_uniform_images)
            wanted = list(dict.fromkeys(ref for ref in candidates if ref not in excluded))
            if not wanted:
                return {}, {}
            options = {}
            if isinstance(cursor, ShardLocalBatches) and cursor.sparse_payload_reads:
                if any(target.shard_of(ref) // self.window_shards != cursor.partition for ref in wanted):
                    options["cache_payload"] = False
            targets = dict(zip(*target.read_image_batch(wanted, **options), strict=True))
            uniform = self._uniform_refs(wanted, targets)
            for ref in uniform:
                del targets[ref]
            sources = None
            if source is not None:
                sources = dict(zip(*source.read_image_batch(list(targets), **options), strict=True)) if targets else {}
            accepted = targets if sources is None else sources
            missing = [ref for ref in wanted if ref not in accepted]
            if missing:
                with window_exclusion_db(path) as db:
                    for ref in missing:
                        shard = target.shard_of(ref)
                        reason = "reference_decode" if ref in targets else "target_decode"
                        if ref in uniform:
                            reason = "uniform_color"
                        db.execute("INSERT OR IGNORE INTO exclusions VALUES (?,?,?,?)", (shard, pins[shard], ref, reason))
                        targets.pop(ref, None)
                if failures := set(missing) - uniform:
                    logger.warning("(id=%s) Excluded unreadable Webshart image pairs: %s", self.id, failures)
            return targets, sources

        def resolved(bucket, refs):
            targets, sources = decode(refs)
            if targets:
                replacements = cycle(targets)
                return bucket, [ref if ref in targets else next(replacements) for ref in refs], targets, sources

        if batch := resolved(bucket, refs):
            return batch
        # Only a completely unreadable batch needs another rank-owned batch.
        for bucket, refs in self._replacement_batches(cursor):
            if batch := resolved(bucket, refs):
                return batch
        raise ValueError(f"No eligible Webshart samples remain for data rank {cursor.spec.dp_rank} in {self.id!r}.")

    def _replacement_batches(self, cursor):
        if not isinstance(cursor, ShardLocalBatches):
            probe = copy(cursor)
            probe.prefill = None
            for _ in range(cursor.batches - 1):
                probe.position %= probe.batches
                yield probe.next_batch()
            return
        # Read the rest of this rank's schedule, then wrap to its consumed prefix.
        with closing(self.open_checkpoint_epoch(cursor.spec, cursor.version)) as probe:
            probe.load_state_dict(cursor.state_dict())
            yield from iter(probe.next_batch, None)
        with closing(self.open_checkpoint_epoch(cursor.spec, cursor.version)) as probe:
            yield from islice(iter(probe.next_batch, None), cursor.position - 1)

    def resolve_window_batch(self, cursor, bucket, refs):
        partition = cursor.partition
        if isinstance(cursor, ShardLocalBatches):

            def decode(bucket, refs):
                groups = defaultdict(list)
                for i, ref in enumerate(refs):
                    groups[self.data_backend.shard_of(ref) // self.window_shards].append((i, ref))
                resolved, images = [None] * len(refs), {}
                windows, decoded = {}, None
                if cursor.sparse_payload_reads and groups.keys() - {partition}:
                    windows = {owner: self._open_training_partition(owner) for owner in groups}
                    requested = list(
                        dict.fromkeys(
                            ref for owner, items in groups.items() for _, ref in items if ref not in windows[owner].excluded
                        )
                    )
                    decoded = dict(zip(*self.data_backend.read_image_batch(requested, cache_payload=False), strict=True))
                for owner, items in groups.items():
                    paths = [ref for _, ref in items]
                    if decoded is None:
                        replacements, pixels = self.read_window_batch(owner, bucket, paths)
                    else:
                        replacements, pixels = self._read_window_batch(windows[owner], bucket, paths, initial=decoded)
                    images.update(pixels)
                    for (i, _), ref in zip(items, replacements):
                        resolved[i] = ref
                if images:
                    pads = cycle(images)
                    resolved = [ref if ref is not None else next(pads) for ref in resolved]
                    return self.data_backend.shard_of(resolved[0]) // self.window_shards, bucket, resolved, images

            if result := decode(bucket, refs):
                return result
            if not cursor.rank_owned and cursor.spec.shuffle_seed is None:
                # All ranks can skip an unreadable global batch. A carried tail on another
                # rank may still supply a replacement for this rank's empty slice.
                if result := decode(bucket, cursor.global_batch()):
                    owner, bucket, valid, images = result
                    start = cursor.spec.dp_rank * cursor.spec.batch_size
                    return owner, bucket, valid[start : start + cursor.spec.batch_size], images
                return partition, bucket, [], {}
            for bucket, refs in self._replacement_batches(cursor):
                if result := decode(bucket, refs):
                    return result
            raise ValueError(f"No decodable Webshart samples remain for data rank {cursor.spec.dp_rank} in {self.id!r}.")
        refs, images = self.read_window_batch(partition, bucket, refs)
        spec = cursor.spec
        if refs or spec.shuffle_seed is None:
            return partition, bucket, refs, images

        # Skipping a step on just one data rank would unbalance the distributed epoch.
        empty_bucket = bucket
        for offset in range(cursor.partition_count):
            partition = cursor.shard_at((cursor.window + offset) % cursor.partition_count)
            window = self._open_training_partition(partition)
            for bucket, members in sorted(window.buckets.items()):
                if offset == 0 and bucket == empty_bucket:
                    continue
                owned = members[spec.dp_rank :: spec.dp_size]
                if owned:
                    refs, images = self.read_window_batch(partition, bucket, list(islice(cycle(owned), spec.batch_size)))
                    if refs:
                        return partition, bucket, refs, images
        raise ValueError(f"No decodable Webshart samples remain for data rank {spec.dp_rank} in dataset {self.id!r}.")

    def _window_buckets(self, partition):
        window = self._open_training_partition(partition)
        return window.revision, window.buckets

    def open_checkpoint_epoch(self, spec, version):
        if version in (WebshartEpoch.version, WindowedWebshartEpoch.version):
            if self.data_backend.format == "tar" and not (self.active_dataset_config.get("webshart") or {}).get(
                "sampling_order"
            ):
                spec = replace(spec, sampling_order="shuffled")
            return self._open_legacy_epoch(spec)
        return self.open_epoch(spec, legacy=version == ShardLocalBatches.legacy_version)

    def open_epoch(self, spec, *, legacy=False):
        if spec.policy == "global":
            return self._open_legacy_epoch(spec)
        width = self.window_shards
        count = self.data_backend.num_shards()
        shard_at = prefill = None
        if spec.policy == "rank_shard_local":
            owned = len(range(spec.dp_rank, count, spec.dp_size))
            if count < spec.dp_size:
                raise ValueError("Rank-owned Webshart sampling requires at least one shard per data rank.")
            if spec.shuffle_seed is not None or spec.sampling_order == "shuffled":
                from webshart.parquet_prefill import shard_order

                seed = spec.rank_shuffle_seed if spec.shuffle_seed is not None else (spec.seed + spec.epoch - 1) % (1 << 64)
                order = shard_order(owned, seed, group_size=1, prefix_groups=0)
                shard_at = order.__getitem__
            prefill = self.data_backend.sequential_prefill(1)
        elif spec.shuffle_seed is not None:
            shard_at, prefill = self.data_backend.seeded_shards(spec.rank_shuffle_seed)
        elif spec.sampling_order == "shuffled":
            seed = (spec.seed + spec.epoch - 1) % (1 << 64)
            shard_at, prefill = self.data_backend.seeded_shards(seed, window_shards=width)
        else:
            prefill = self.data_backend.sequential_prefill(width)
        if self._window_recipe is not None:
            read = self._window_buckets
            source = self._source_description()["source_revision"]
            view = self._window_revision
        else:
            f = self._open_membership()
            try:
                self._check_publication(MembershipPages.open(f))
                f.seek(0)
                read = PublishedShardWindows(f, self.data_backend.shard_of, width)
            except BaseException:
                f.close()
                raise
            source = read.pages.header.get("source_revision")
            view = read.pages.header["view_revision"]
        return ShardLocalBatches(
            spec,
            source,
            view,
            ceil(count / width),
            read,
            window_shards=width,
            prefill=self.data_backend.aspect_batch_prefill(
                prefill, rank=spec.dp_rank if spec.policy == "rank_shard_local" else None
            ),
            legacy=legacy,
            sparse_payload_reads=self.data_backend.supports_sparse_payload_reads is True,
            shard_at=shard_at,
            shard_of=self.data_backend.shard_of,
        )

    def _open_legacy_epoch(self, spec):
        shard_at, prefill = None, None
        if spec.shuffle_seed is not None:
            shard_at, prefill = self.data_backend.seeded_shards(spec.rank_shuffle_seed)
        if self._window_recipe is not None:
            partitions = ceil(self.data_backend.num_shards() / self.window_shards)
            if shard_at is None:
                prefill = self.data_backend.sequential_prefill(self.window_shards)
                if spec.sampling_order == "shuffled":
                    prefill = self.data_backend.aspect_batch_prefill(prefill)
            return WindowedWebshartEpoch(
                spec,
                self._source_description()["source_revision"],
                self._window_revision,
                partitions,
                self._window_buckets,
                window_shards=self.window_shards,
                prefill=prefill,
                shard_at=shard_at,
            )
        source = self._open_membership()
        try:
            if self.native_policy:
                self._check_publication(MembershipPages.open(source))
                source.seek(0)
            if self.native_policy == "shard_local" and spec.sampling_order == "sequential" and shard_at is None:
                prefill = self.data_backend.aspect_batch_prefill(self.data_backend.sequential_prefill(1))
            return WebshartEpoch(
                source,
                spec,
                self.data_backend.shard_of,
                shard_at=shard_at,
                shard_count=self.data_backend.num_shards() if shard_at else 0,
                prefill=prefill,
            )
        except BaseException:
            source.close()
            raise

    def deferred_batch_budget(self, spec):
        if self._window_epoch_rows is None:
            return self.runtime_args.max_train_steps * spec.accumulation
        # Filtering, incomplete aspect buckets and the shortest data rank can only reduce this ceiling.
        return self._window_epoch_rows * (1 + spec.repeats) // (spec.batch_size * spec.dp_size)

    def scheduled_batches(self, spec, *, checkpoint_cursor=None):
        if isinstance(checkpoint_cursor, WebshartEpoch) and spec.shuffle_seed is not None:
            return checkpoint_cursor.batches
        if self._window_recipe is not None:
            return None
        with self._open_membership() as source:
            return self._describe_pages(MembershipPages.open(source), spec).batches

    def _source_description(self):
        if self.data_backend.format != "parquet":
            return (
                {"source_revision": self._tar_catalogue}
                if getattr(self, "_tar_catalogue", None) and self._published is None
                else {}
            )
        dataset = self.data_backend.dataset
        return {"source_revision": dataset.fingerprint, "physical_rows": getattr(dataset, "physical_row_count", None)}

    def _read_membership(self, stream):
        events = iter(ijson.parse(stream))
        expected_digest = None
        for prefix, event, value in events:
            if prefix == "geometry_sha256" and event == "string":
                expected_digest = value
            if prefix == "scan_in_progress" and event == "boolean" and value:
                raise ValueError("Webshart scan is incomplete; finish the dataset scan before preparing text embeddings.")
            if prefix == "aspect_ratio_bucket_indices" and event == "start_map":
                return chain.from_iterable(refs for _, refs in bucket_groups_from_events(events)), expected_digest
        raise ValueError("Missing aspect_ratio_bucket_indices in Webshart bucket metadata.")

    def open_validation(self):
        if not self.native_policy:
            return ValidationCursor(self.iter_validation_cycles)
        return IndexedValidationCursor(self._open_membership, self._check_publication)

    def iter_validation_cycles(self):
        with self._open_membership() as stream:
            while True:
                stream.seek(0)
                pages = MembershipPages.open(stream)
                if pages is not None:
                    yield pages.iter_refs(None, 0, pages.count())
                else:
                    refs, _ = self._read_membership(stream)
                    yield refs

    @contextmanager
    def open_preparation_view(self, *, worker=0, workers=1):
        with self._open_membership() as stream, ExitStack() as stack:
            pages = MembershipPages.open(stream)
            if self.native_policy:
                self._check_publication(pages)
            if pages is None:
                refs, expected_digest = self._read_membership(stream)
                refs = islice(refs, worker, None, workers)
            else:
                refs = pages.partition(worker, workers)
                expected_digest = pages.header.get("geometry_sha256")
            lookup = self
            if self._transforms is None and (expected_digest is not None or self.data_backend.exists(self.metadata_file)):
                lookup = self._open_geometry(stack, pages.header if pages else {}, expected_digest)
            elif self.native_policy:
                view = DatasetReadView(pages.header["view_revision"])
                lookup = SimpleNamespace(get_metadata_by_filepath=lambda ref: self.get_view_metadata((ref,), view)[0])
            yield PreparationView(refs, lookup)

    def save_cache(self, enforce_constraints: bool = False, *, scan_in_progress: bool = False):
        if self.native_policy:
            return
        if enforce_constraints:
            self._enforce_min_bucket_size()
        self._enforce_min_aspect_ratio()
        self._enforce_max_aspect_ratio()

        if self.read_only:
            logger.debug("Metadata backend is read-only. Skipping save.")
            return

        cache_data = {
            "scan_in_progress": scan_in_progress,
            **self._source_description(),
            "geometry_sha256": self._geometry_digest,
            "config": make_public_config_serializable(self.active_dataset_config),
        }
        if self.filtering_statistics is not None:
            cache_data["filtering_statistics"] = self.filtering_statistics
        self.data_backend.write_membership(self.cache_file, self.aspect_ratio_bucket_indices, cache_data)

    def _open_geometry(self, stack, header, digest):
        if header.get("geometry_format") == "sqlite-v1":
            path = self.data_backend._cache_path(self.metadata_file)
            db = stack.enter_context(closing(read_snapshot(path, digest)))
            return geometry_lookup(self.data_backend._cache_path(self.cache_file), header, db)
        if not self.data_backend.exists(self.metadata_file):
            raise ValueError("Published Webshart geometry is missing. Run a new scan.")
        source = stack.enter_context(self.data_backend.open_file(self.metadata_file, "rb"))
        return stack.enter_context(open_geometry(source, digest))

    def conditioning_ref(self, pairing_key):
        return self.data_backend.conditioning_ref(pairing_key, admits=self.admits_related_sample)

    def admits_related_sample(self, ref):
        """Check the target view's membership before a related sample can be read."""
        if not self.native_policy:
            return True
        if self._window_recipe is not None and self.on_demand_pair_id is not None:
            key = self.data_backend.normalize_sample_id(ref)
            window = self._open_training_partition(self.data_backend.shard_of(key) // self.window_shards)
            return key in window.records and key not in window.excluded
        if self._published is None:
            raise ValueError("Scan this Webshart dataset before resolving related samples.")
        if self._published.get("geometry_format") != "sqlite-v1":
            return True
        return self._membership_contains()(self.data_backend.normalize_sample_id(ref))

    def _membership_contains(self):
        lookup = self._geometry_lookup()
        if self._accepted_geometry is None:
            publication = self.data_backend._cache_path(self.cache_file)
            self._accepted_geometry = accepted_geometry_predicate(lookup, publication, self._published, self._snapshot)
        return self._accepted_geometry

    def get_metadata_by_filepath(self, filepath):
        if not self.native_policy or self._published is None:
            return super().get_metadata_by_filepath(filepath)
        refs = filepath if isinstance(filepath, (tuple, list)) else (filepath,)
        for record in self.get_metadata_batch(refs):
            if record is not None:
                return record
        return None

    def _geometry_lookup(self):
        if self._snapshot is None:
            with ExitStack() as stack:
                self._lookup = self._open_geometry(stack, self._published, self._geometry_digest)
                self._snapshot = stack.pop_all()
        return self._lookup

    def get_metadata_batch(self, refs):
        if not self.native_policy or self._published is None:
            return super().get_metadata_batch(refs)
        return self._published_metadata_batch([self.data_backend.normalize_sample_id(ref) for ref in refs])

    def get_view_metadata(self, refs, view):
        self.validate_read_view(view)
        refs = [self.data_backend.normalize_sample_id(ref) for ref in refs]
        if self._window_recipe is not None:
            if view.partition is None and self.on_demand_pair_id is None:
                raise ValueError("A Webshart training shard window is required to read geometry.")
            by_partition = defaultdict(list)
            for ref in refs:
                by_partition[self.data_backend.shard_of(ref) // self.window_shards].append(ref)
            found = {}
            for owner, members in by_partition.items():
                window = self._open_training_partition(owner)
                for ref in members:
                    record = window.records.get(ref)
                    if record and record.get("_webshart_deferred_json"):
                        record = record.copy()
                        del record["_webshart_deferred_json"]
                        record["json_metadata"] = self.data_backend.get_sample_metadata(ref)["json_metadata"]
                        window.records[ref] = record
                    found[ref] = record
            records = [found[ref] for ref in refs]
        else:
            records = self._published_metadata_batch(refs)
        if view.epoch in (None, 1) or not self.recrops_lazily:
            return records
        return [
            (
                None
                if record is None
                else recrop_record(
                    record, random.Random(f"{view.seed}:recrop-v{self.epoch_recrop_version}:{view.epoch}:{ref}")
                )
            )
            for ref, record in zip(refs, records, strict=True)
        ]

    def _published_metadata_batch(self, refs):
        if self._transforms is None:
            return self._geometry_lookup().get_metadata_batch(refs)
        accepted = self._membership_contains().batch(refs)
        records = iter(self._transforms.read_batch([ref for ref, include in zip(refs, accepted, strict=True) if include]))
        return [next(records) if include else None for include in accepted]

    def _open_transforms(self, settings, shard_revision):
        limit = (self.dataset_config.get("webshart") or {}).get("transform_cache_gb")
        return WebshartTransforms(self.data_backend, settings, shard_revision, limit_gib=limit)

    def enqueue_prepared_metadata(self, records):
        transforms = self._writing_transforms or self._transforms
        if transforms is None:
            super().enqueue_prepared_metadata(records)
        else:
            transforms.enqueue(records)

    def flush_prepared_metadata(self):
        transforms = self._writing_transforms or self._transforms
        if transforms is None:
            super().flush_prepared_metadata()
        else:
            transforms.flush()

    @contextmanager
    def _prepare_transforms(self, settings):
        if settings is None:
            yield
            return
        self._writing_transforms = self._open_transforms(settings, self.data_backend.dataset.source_revision_for_shard)
        try:
            yield
        finally:
            transforms, self._writing_transforms = self._writing_transforms, None
            transforms.close()

    @staticmethod
    def _component_digest(digest, locator, folders, revision, processor=False):
        if not locator:
            return
        root = Path(locator)
        names = ("preprocessor_config.json", "processor_config.json") if processor else ("config.json",)
        if root.is_file():
            files = [root]
        elif root.is_dir():
            directories = [root / folder for folder in folders if folder and (root / folder).is_dir()]
            directories.append(root)
            files = []
            for directory in directories:
                if processor:
                    files = [directory / name for name in names if (directory / name).is_file()]
                else:
                    files = sorted(
                        file
                        for file in directory.iterdir()
                        if file.is_file()
                        and file.suffix in {".json", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf"}
                    )
                if files:
                    break
        else:
            from huggingface_hub import try_to_load_from_cache

            if not root.is_absolute():
                for folder in (*folders, ""):
                    for name in names:
                        snapshot = try_to_load_from_cache(str(locator), str(Path(folder or "") / name), revision=revision)
                        if isinstance(snapshot, str) and "snapshots" in Path(snapshot).parts:
                            parts = Path(snapshot).parts
                            digest.update(parts[parts.index("snapshots") + 1].encode())
                            return
            return
        for file in files:
            with file.open("rb") as data:
                digest.update(json.dumps([file.name, file_digest(data, "sha256").hexdigest()]).encode())

    def _artifact_model_revision(self, kind, config):
        settings = ("model_family", "model_flavour", "pretrained_model_name_or_path", "revision", "variant", "weight_dtype")
        revision = getattr(config, "revision", None)
        base = getattr(config, "pretrained_model_name_or_path", None)
        if kind == "vae":
            settings += ("pretrained_vae_model_name_or_path", "vae_path", "vae_dtype", "vae_tiling", "vae_slicing")
            source = getattr(config, "vae_path", None) or getattr(config, "pretrained_vae_model_name_or_path", None) or base
            components = [(source, ["vae"], revision, False)]
        else:
            settings += (
                "image_encoder_pretrained_model_name_or_path",
                "hunyuan_image_encoder_path",
                "image_encoder_subfolder",
                "image_encoder_revision",
                "image_processor_pretrained_model_name_or_path",
                "image_processor_subfolder",
                "image_processor_revision",
            )
            source = (
                getattr(config, "image_encoder_pretrained_model_name_or_path", None)
                or getattr(config, "hunyuan_image_encoder_path", None)
                or base
            )
            processor = getattr(config, "image_processor_pretrained_model_name_or_path", None) or source
            components = []
            for label, locator, defaults in (
                ("image_encoder", source, ["image_encoder", "vision_encoder"]),
                ("image_processor", processor, ["image_processor", "feature_extractor"]),
            ):
                configured = getattr(config, label + "_subfolder", None)
                folders = [configured] if isinstance(configured, str) else list(configured or ())
                components.append(
                    (
                        locator,
                        folders + defaults,
                        getattr(config, label + "_revision", None) or revision,
                        label == "image_processor",
                    )
                )

        spec = tuple(str(getattr(config, key, None)) for key in settings)
        cached = self._artifact_models.get(kind)
        if cached is not None and cached[0] == spec:
            return cached[1]
        digest = sha256(json.dumps(spec).encode())
        for component in components:
            self._component_digest(digest, *component)
        revision_digest = digest.hexdigest()
        self._artifact_models[kind] = spec, revision_digest
        return revision_digest

    def image_artifact_key(self, ref, kind, model, *, view=None):
        if view is None:
            metadata = self.get_metadata_by_filepath(ref)
        else:
            geometry_view = DatasetReadView(view.revision) if kind == "conditioning" else view
            (metadata,) = self.get_view_metadata((ref,), geometry_view)
        if metadata is None:
            raise ValueError("Image artifacts require prepared Webshart geometry.")
        shard = metadata["webshart"]["shard_idx"]
        if self._window_recipe is not None:
            source_revision = self._source_description()["source_revision"]
            content_revision = self._window_shard_revision(shard)
        else:
            source_revision = self._published.get("source_revision")
            content_revision = self._lookup.shard_revision(shard) if self._published.get("source_pins") else None
        spec = [
            kind,
            ref,
            source_revision,
            content_revision,
            metadata,
            self._artifact_model_revision(kind, model.config),
            {
                key: self.dataset_config.get(key)
                for key in ("crop", "crop_style", "crop_aspect", "video", "dataset_type", "conditioning_config")
            },
        ]
        if self.dataset_config.get("crop") and self.dataset_config.get("crop_style") != "face":
            spec.append("prepared-crop-v1")
        if kind == "vae" and self.recrops_lazily:
            spec.append(view.epoch if view is not None and view.epoch is not None else 1)
        return sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def load_image_metadata(self):
        if self.native_policy:
            if self._window_recipe is None:
                self.reload_cache(set_config=False)
            return
        self._geometry_digest = None
        self.image_metadata = {}
        self.image_metadata_loaded = False
        if getattr(self, "_stored_geometry_digest", None):
            path = self.data_backend._cache_path(self.metadata_file)
            with closing(read_snapshot(path, self._stored_geometry_digest)) as db:
                self.image_metadata = {
                    ref: json.loads(record) for ref, record in db.execute("SELECT ref, record FROM geometry")
                }
            self.image_metadata_loaded = True
            return
        if self.data_backend.exists(self.metadata_file):
            raw = self.data_backend.read(self.metadata_file)
            self._geometry_digest = sha256(raw if isinstance(raw, bytes) else raw.encode()).hexdigest()
            self.image_metadata = json.loads(raw)
            for metadata in self.image_metadata.values():
                metadata.pop("captions", None)
            self.image_metadata_loaded = True

    def save_image_metadata(self):
        if self.native_policy:
            return
        self._geometry_digest = self.data_backend.write_geometry(self.metadata_file, self.image_metadata)
        self.image_metadata_loaded = True

    def _all_shard_indices(self) -> range:
        return range(self.data_backend.num_shards())

    def _sample_id_from_entry(self, shard_idx: int, entry: dict) -> str:
        if "sample_idx" not in entry:
            raise ValueError("Webshart sample bucket entries must include sample_idx.")
        return self.data_backend.sample_id(shard_idx, int(entry["sample_idx"]), str(entry["filename"]))

    @staticmethod
    def _coerce_positive_number(value: Any, value_type):
        try:
            result = value_type(value)
        except (TypeError, ValueError):
            return None
        return result if result > 0 else None

    @staticmethod
    def _ffprobe_video_path(probe_path: str) -> dict:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,nb_frames,avg_frame_rate,r_frame_rate,duration",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                probe_path,
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        probe = json.loads(result.stdout) if result.stdout else {}
        streams = probe.get("streams") or []
        stream = streams[0] if streams else {}
        width = WebshartMetadataBackend._coerce_positive_number(stream.get("width"), int)
        height = WebshartMetadataBackend._coerce_positive_number(stream.get("height"), int)
        metadata = {"original_size": (width, height)} if width and height else {}

        num_frames = WebshartMetadataBackend._coerce_positive_number(stream.get("nb_frames"), int)
        if num_frames:
            metadata["num_frames"] = num_frames
        duration = WebshartMetadataBackend._coerce_positive_number(
            stream.get("duration") or (probe.get("format") or {}).get("duration"),
            float,
        )
        if duration:
            metadata["video_duration"] = duration
        return metadata

    def _probe_video_metadata(self, sample_path: str, file_metadata: Optional[dict] = None) -> dict:
        if shutil.which("ffprobe") is None:
            return {}

        suffix = Path(self.data_backend.parse_sample_id(sample_path).filename).suffix or ".mp4"
        probe_path = None
        try:
            range_reader = getattr(self.data_backend, "read_sample_head_tail", None)
            if callable(range_reader):
                try:
                    head, tail, total_size = range_reader(sample_path, file_metadata=file_metadata)
                    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
                        probe_path = handle.name
                        handle.truncate(total_size)
                        handle.seek(0)
                        handle.write(head)
                        handle.seek(total_size - len(tail))
                        handle.write(tail)
                    metadata = self._ffprobe_video_path(probe_path)
                    if metadata.get("original_size"):
                        return metadata
                except Exception as exc:
                    logger.debug("Unable to range-probe Webshart video %s: %s", sample_path, exc)
                finally:
                    if probe_path:
                        Path(probe_path).unlink(missing_ok=True)
                        probe_path = None

            payload = self.data_backend.read(sample_path)
            if not payload:
                return {}
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
                handle.write(payload)
                probe_path = handle.name
            return self._ffprobe_video_path(probe_path)
        except Exception as exc:
            logger.debug("Unable to probe Webshart video %s: %s", sample_path, exc)
            return {}
        finally:
            if probe_path:
                Path(probe_path).unlink(missing_ok=True)

    def _metadata_for_entry(self, shard_metadata: dict, filename: str, entry: dict, sample_path: str) -> dict:
        file_metadata = shard_metadata.get(filename, {}) or {}
        if (
            self.dataset_type is DatasetType.VIDEO
            and self.data_backend.caption_key is not None
            and self.data_backend.format != "parquet"
        ):
            file_metadata = self.data_backend.get_sample_metadata(sample_path)
        width = entry.get("width", file_metadata.get("width"))
        height = entry.get("height", file_metadata.get("height"))
        metadata = {
            "webshart": {
                "shard_idx": entry.get("shard_idx"),
                "sample_idx": entry.get("sample_idx"),
                "filename": filename,
                "offset": entry.get("offset", file_metadata.get("offset")),
                "size": entry.get("size", file_metadata.get("size")),
                "json_path": file_metadata.get("json_path"),
            },
        }
        if width is not None and height is not None:
            metadata["original_size"] = (int(width), int(height))
        json_metadata = file_metadata.get("json_metadata") or {}
        if json_metadata:
            metadata["json_metadata"] = json_metadata
        if "json_path" in file_metadata:
            metadata["json_path"] = file_metadata["json_path"]

        if self.dataset_type is DatasetType.VIDEO:
            fps = self._coerce_positive_number(json_metadata.get("fps"), float)
            num_frames = self._coerce_positive_number(
                json_metadata.get("frame", json_metadata.get("num_frames")),
                int,
            )
            duration = self._coerce_positive_number(
                json_metadata.get("seconds", json_metadata.get("duration")),
                float,
            )
            if fps:
                metadata["fps"] = fps
            if num_frames:
                metadata["num_frames"] = num_frames
            if duration:
                metadata["video_duration"] = duration
            if "original_size" not in metadata:
                probed = self._probe_video_metadata(sample_path, file_metadata=file_metadata)
                for key, value in probed.items():
                    metadata.setdefault(key, value)
        return metadata

    def _prepare_bucket_entry(
        self,
        shard_metadata: dict,
        entry: dict,
        sample_path: str,
        require_captions: bool,
        recipe: PreparationGeometry | None = None,
        cached: dict | None = None,
        *,
        window_captions: dict[str, CaptionValue] | None = None,
    ) -> tuple[dict, Optional[tuple[str, dict]], Optional[Exception]]:
        try:
            filename = str(entry["filename"])
            sample_metadata = self._metadata_for_entry(shard_metadata, filename, entry, sample_path)
            if cached is not None:
                width, height = cached["target_size"]
                prepared = (
                    (f"{width}x{height}", {**sample_metadata, **cached})
                    if self.meets_resolution_requirements(image_metadata=sample_metadata, dataset_config=recipe.config)
                    else None
                )
            else:
                prepared = self._prepare_metadata(sample_path, sample_metadata, recipe)
            if (
                prepared is not None
                and self.dataset_type is not DatasetType.VIDEO
                and self.data_backend.format == "tar"
                and self.data_backend.caption_key is not None
                and sample_metadata.get("json_path")
                and "json_metadata" not in sample_metadata
            ):
                payload = self.data_backend.get_sample_metadata(sample_path).get("json_metadata")
                if payload:
                    sample_metadata["json_metadata"] = prepared[1]["json_metadata"] = payload
            if (
                prepared is not None
                and require_captions
                and not self._entry_has_caption(
                    shard_metadata,
                    entry,
                    sample_path,
                    window_captions=window_captions,
                    json_metadata=sample_metadata.get("json_metadata"),
                )
            ):
                raise CaptionNotFoundError(f"Could not find caption for {sample_path}")
            return sample_metadata, prepared, None
        except Exception as exc:
            return {}, None, exc

    def _prepare_metadata(
        self, sample_path: str, sample_metadata: dict, recipe: PreparationGeometry | None = None
    ) -> Optional[tuple[str, dict]]:
        if not sample_metadata or "original_size" not in sample_metadata:
            return None
        config = recipe.config if recipe is not None else self.active_dataset_config
        if not self.meets_resolution_requirements(image_metadata=sample_metadata, dataset_config=config):
            return None
        if recipe is not None:
            prepared_sample = recipe.prepare(self.id, sample_path, sample_metadata)
        else:
            prepared_sample = TrainingSample(
                image=None,
                data_backend_id=self.id,
                image_metadata=sample_metadata,
                image_path=sample_path,
                data_backend_config=config,
            ).prepare()
        sample_metadata.update(prepared_fields(prepared_sample))
        aspect_ratio = sample_metadata["aspect_ratio"]
        if self.dataset_type is DatasetType.VIDEO and self.bucket_strategy == "resolution_frames":
            target_width, target_height = prepared_sample.target_size
            bucket_key, rounded_frames = self._compute_video_bucket(
                target_width,
                target_height,
                sample_metadata["num_frames"],
            )
            sample_metadata["bucket_frames"] = rounded_frames
        elif recipe is not None:
            width, height = prepared_sample.target_size
            bucket_key = f"{width}x{height}"
        else:
            bucket_key = str(round(aspect_ratio, 2))
        if recipe is not None:
            sample_metadata["prepared_geometry"] = True
        return bucket_key, sample_metadata

    def _entries_for_shard(self, shard_idx: int) -> list[dict]:
        if self.dataset_type is not DatasetType.VIDEO:
            fields = ("width", "height") if self.data_backend.supports_caption_projection is True else None
            shard_bucket_results = self.data_backend.list_shard_sample_aspect_buckets(
                [shard_idx],
                dataset_filter=self.dataset_filter,
                **self._row_filter_kwargs,
                **({"metadata_fields": fields} if fields is not None else {}),
            )
            if not shard_bucket_results:
                return []
            shard_bucket_data = shard_bucket_results[0]
            return [entry for entries in shard_bucket_data.get("buckets", {}).values() for entry in entries]

        entries = []
        for sample in self.data_backend.list_samples_in_shard(
            shard_idx, dataset_filter=self.dataset_filter, **self._row_filter_kwargs
        ):
            sample_idx = int(sample["sample_idx"])
            filename = str(sample["filename"])
            if WebshartDataBackend.filename_suffix(filename).strip(".") not in video_file_extensions:
                continue
            entries.append({"sample_idx": sample_idx, "filename": filename})
        return entries

    def _entry_has_caption(
        self,
        shard_metadata: dict,
        entry: dict,
        sample_path: str,
        *,
        window_captions: dict[str, CaptionValue] | None = None,
        json_metadata: dict | None = None,
    ) -> bool:
        file_metadata = shard_metadata.get(str(entry["filename"]), {}) or {}
        if self.data_backend.format == "tar" and self.data_backend.caption_key is not None and json_metadata is not None:
            file_metadata = {**file_metadata, "json_metadata": json_metadata}
        if (
            self.data_backend.format == "parquet"
            and self.data_backend.caption_key is None
            and isinstance(file_metadata.get("caption_present"), bool)
        ):
            return file_metadata["caption_present"]
        # A JSON member can override indexed caption fields. Read it only when its
        # contents are absent from the index and this sample passed geometry filters.
        indexed_caption = self.data_backend.caption_key is not None and (
            file_metadata.get("json_metadata") is not None or not file_metadata.get("json_path")
        )
        if self.data_backend.format == "parquet" or (self.data_backend.format == "tar" and indexed_caption):
            caption = self.data_backend._caption_from_metadata(file_metadata)
            if window_captions is not None and caption:
                window_captions[sample_path] = caption
            return bool(caption)
        if self.data_backend.caption_key is not None:
            return bool(self.data_backend.get_caption(sample_path))
        if file_metadata.get("captions"):
            return True
        caption_member = self.data_backend.caption_sidecar_filename(str(entry["filename"]))
        return caption_member in shard_metadata

    def compute_aspect_ratio_bucket_indices(self, ignore_existing_cache: bool = False, progress_callback=None):
        logger.info("Building aspect ratio buckets from webshart metadata...")
        statistics = _empty_filtering_statistics()
        backend_config = self.active_dataset_config or {}
        captions = DatasetRuntime.caption_config(backend_config, self.runtime_args)
        require_captions = captions["caption_strategy"] == "webshart" and captions["use_captions"]

        if getattr(self, "native_policy", None):
            if ignore_existing_cache and self._published and self._published.get("source_pins"):
                self._refresh_native_view(backend_config, statistics, require_captions, progress_callback)
            else:
                self._publish_native_view(
                    backend_config, statistics, require_captions, ignore_existing_cache, progress_callback
                )
            return

        if not ignore_existing_cache:
            self.reload_cache()
            existing_files = (
                set().union(*self.aspect_ratio_bucket_indices.values()) if self.aspect_ratio_bucket_indices else set()
            )
            statistics["skipped"]["already_exists"] = len(existing_files)
        else:
            self.aspect_ratio_bucket_indices = {}
            self.image_metadata = {}
            existing_files = set()

        existing_files.update(self.removed_samples)
        last_save_time = time.time()
        for key, ref, record in self._scan_rows(existing_files, statistics, require_captions, progress_callback):
            self.aspect_ratio_bucket_indices.setdefault(key, []).append(ref)
            self.enqueue_prepared_metadata({ref: record})
            if time.time() - last_save_time >= self.metadata_update_interval:
                self.flush_prepared_metadata()
                self.save_cache(enforce_constraints=False, scan_in_progress=True)
                last_save_time = time.time()

        self.filtering_statistics = statistics
        self.flush_prepared_metadata()
        self.save_cache(enforce_constraints=True)
        self._sync_image_files_with_buckets()
        if self.bucket_report:
            self.bucket_report.update_statistics(statistics)
            self.bucket_report.record_bucket_snapshot("post_refresh", self.aspect_ratio_bucket_indices)

    def _geometry_recipe(self, config):
        sizing = ImageGeometry(
            MultiaspectImage._get_alignment(args=self.runtime_args),
            MultiaspectImage._get_rounding(2, args=self.runtime_args),
        )
        seed = getattr(self.runtime_args, "seed", None) or 0
        model_geometry = SimpleNamespace(MAXIMUM_CANVAS_SIZE=self.maximum_canvas_size)
        return PreparationGeometry(deepcopy(config), sizing, seed, model_geometry)

    def _scan_rows(
        self,
        existing_files,
        statistics,
        require_captions,
        progress_callback,
        *,
        recipe=None,
        shard_indices=None,
        stop=None,
        transforms=None,
        window_captions: dict[str, CaptionValue] | None = None,
    ):
        if recipe is None and self.native_policy:
            recipe = self._geometry_recipe(self.dataset_config)
        show_progress = shard_indices is None
        if show_progress:
            shard_indices = self._all_shard_indices()
        total_shards = len(shard_indices)
        if show_progress:
            shard_indices = tqdm(
                shard_indices, total=total_shards, desc="Processing webshart metadata", leave=False, ncols=100
            )
        worker_count = max(1, int(getattr(self.data_backend, "parallel_downloads", 1)))
        executor = (
            ThreadPoolExecutor(max_workers=worker_count)
            if self.dataset_type is DatasetType.VIDEO and worker_count > 1
            else None
        )
        fraction_filter = self.dataset_filter if self.dataset_filter and self.dataset_filter.fraction_limits else None
        prepare_entry = self._prepare_bucket_entry
        if window_captions is not None:
            prepare_entry = partial(prepare_entry, window_captions=window_captions)

        try:
            for shard_idx in shard_indices:
                if (
                    self.max_num_samples is not None
                    and statistics["total_processed"] + len(existing_files) >= self.max_num_samples
                ):
                    break

                projected = (
                    self.data_backend.supports_caption_projection is True and self.dataset_type is not DatasetType.VIDEO
                )
                native_rows = bool(
                    self.native_policy
                    and self.data_backend.format == "parquet"
                    and self.dataset_type is not DatasetType.VIDEO
                )
                fields = {"width", "height", "json_path", "json_metadata", "offset", "size"}
                if fraction_filter:
                    fields.update(fraction_filter.fraction_limits)
                caption_presence = (
                    require_captions
                    and projected
                    and self.data_backend.metadata is not None
                    and self.data_backend.caption_key is None
                    and "metadata_path" in self.data_backend.dataset.get_shard_info(shard_idx)
                )
                if caption_presence:
                    fields.add("caption_present")
                elif require_captions and (projected or native_rows):
                    fields.update(self.data_backend.caption_fields())
                if native_rows:
                    projection = getattr(self.data_backend.loader, "iter_samples_in_shard", None)
                    if projection is None:
                        raise ImportError("Native Parquet sampling requires Webshart projected sample iteration.")
                    shard_entries = (
                        row
                        for row in projection(shard_idx, metadata_fields=fields, batch_size=128, **self._row_filter_kwargs)
                        if (row.get("width") or 0) > 0
                        and (row.get("height") or 0) > 0
                        and (
                            self.dataset_filter is None
                            or not self.dataset_filter.path_active()
                            or self.dataset_filter.matches_path(row["filename"])
                        )
                    )
                else:
                    shard_entries = self._entries_for_shard(shard_idx)
                shard_metadata = None if projected or native_rows else self.data_backend.get_shard_metadata(shard_idx)
                candidates = (
                    (entry, ref)
                    for entry in shard_entries
                    if (ref := self._sample_id_from_entry(shard_idx, entry)) not in existing_files
                )
                chunk_size = 128 if projected or native_rows else max(1, worker_count * 2)
                while True:
                    if stop is not None and stop.is_set():
                        raise CancelledError()
                    remaining = (
                        chunk_size
                        if self.max_num_samples is None
                        else self.max_num_samples - statistics["total_processed"] - len(existing_files)
                    )
                    if remaining <= 0:
                        break
                    chunk = [
                        ({**entry, "shard_idx": shard_idx}, ref)
                        for entry, ref in islice(candidates, min(chunk_size, remaining))
                    ]
                    if not chunk:
                        break
                    if native_rows:
                        shard_metadata = {entry["filename"]: entry for entry, _ in chunk}
                    elif projected:
                        rows = self.data_backend.dataset.read_metadata_rows(
                            shard_idx, [entry["sample_idx"] for entry, _ in chunk], fields=fields
                        )
                        shard_metadata = {entry["filename"]: row for (entry, _), row in zip(chunk, rows, strict=True)}
                    if fraction_filter:
                        accepted = [
                            (entry, ref)
                            for entry, ref in chunk
                            if fraction_filter.matches_fractions(shard_metadata.get(entry["filename"], {}))
                        ]
                        statistics["skipped"]["fraction_filter"] += len(chunk) - len(accepted)
                        if not accepted:
                            continue
                        chunk = accepted
                    if caption_presence:
                        missing = [
                            entry
                            for entry, _ in chunk
                            if not isinstance(shard_metadata[entry["filename"]].get("caption_present"), bool)
                        ]
                        if missing:
                            rows = self.data_backend.dataset.read_metadata_rows(
                                shard_idx,
                                [entry["sample_idx"] for entry in missing],
                                fields=self.data_backend.caption_fields(),
                            )
                            for entry, row in zip(missing, rows, strict=True):
                                shard_metadata[entry["filename"]].update(row)
                    if transforms is not None:
                        cached = transforms.read_cached_batch([ref for _, ref in chunk])
                        results = [
                            prepare_entry(shard_metadata, entry, ref, require_captions, recipe, record)
                            for (entry, ref), record in zip(chunk, cached, strict=True)
                        ]
                    elif executor is None:
                        results = [
                            prepare_entry(shard_metadata, entry, sample_path, require_captions, recipe)
                            for entry, sample_path in chunk
                        ]
                    else:
                        results = executor.map(
                            lambda item: prepare_entry(shard_metadata, item[0], item[1], require_captions, recipe),
                            chunk,
                        )

                    writes = {}
                    for index, ((entry, sample_path), (sample_metadata, prepared, error)) in enumerate(
                        zip(chunk, results, strict=True)
                    ):
                        if isinstance(error, CaptionNotFoundError):
                            statistics["skipped"]["caption_missing"] += 1
                            continue
                        if error is not None:
                            logger.error("Error processing webshart bucket entry %s: %s", entry, error)
                            statistics["skipped"]["error"] += 1
                            continue
                        if prepared is None:
                            if sample_metadata:
                                statistics["skipped"]["too_small"] += 1
                            else:
                                statistics["skipped"]["metadata_missing"] += 1
                            continue
                        bucket_key, sample_metadata = prepared
                        statistics["total_processed"] += 1
                        if transforms is not None and cached[index] is None:
                            writes[sample_path] = sample_metadata
                        yield bucket_key, sample_path, sample_metadata
                    if writes:
                        transforms.enqueue(writes)

                if progress_callback is not None:
                    progress_callback(shard_idx + 1, total_shards)
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

    def _allows_native_aspect(self, key, recipe):
        if not (self.minimum_aspect_ratio or self.maximum_aspect_ratio):
            return True
        width, height = (int(side) for side in key.split("@", 1)[0].split("x"))
        aspect = width / height
        if "@" not in key:
            aspect = round(MultiaspectImage.calculate_image_aspect_ratio((width, height), geometry=recipe.sizing), 2)
        return not (
            (self.minimum_aspect_ratio and aspect < self.minimum_aspect_ratio)
            or (self.maximum_aspect_ratio and aspect > self.maximum_aspect_ratio)
        )

    def _write_native_geometry(self, writer, rows, exclusions):
        pinned_shard = None
        pin_source = self.data_backend.format == "parquet"
        prepared = {}
        for bucket, ref, record in rows:
            shard = record["webshart"]["shard_idx"]
            if pin_source and shard != pinned_shard:
                writer.pin_shard(shard, self.data_backend.dataset.source_revision_for_shard(shard))
                pinned_shard = shard
            if exclusions is None or exclusions.execute("SELECT 1 FROM exclusions WHERE ref=?", (ref,)).fetchone() is None:
                if self._writing_transforms is None:
                    writer.add(bucket, ref, record, shard=shard)
                else:
                    writer.add(bucket, ref, None, shard=shard)
                    prepared[ref] = record
                    if len(prepared) >= 128:
                        self.enqueue_prepared_metadata(prepared)
                        prepared = {}
        if prepared:
            self.enqueue_prepared_metadata(prepared)

    def _partition_cache_path(self, root, indices, rules, exclusions):
        if self.max_num_samples is not None or self.dataset_type is DatasetType.VIDEO:
            return None
        source = self.data_backend.prepared_partition_identity(indices)
        if source is None:
            return None
        digest = sha256(b"webshart-prepared-group-v1")
        digest.update(json.dumps([source, rules], sort_keys=True, separators=(",", ":")).encode())
        if exclusions is not None:
            for shard in indices:
                prefix = f"{self.data_backend.SAMPLE_PREFIX}{shard}/"
                for (ref,) in exclusions.execute(
                    "SELECT ref FROM exclusions WHERE ref>=? AND ref<? ORDER BY ref", (prefix, f"{prefix[:-1]}0")
                ):
                    digest.update(json.dumps(ref).encode())
        return root / f"{digest.hexdigest()}.json"

    def _prepare_native_partitions(
        self, writer, rules, statistics, require_captions, progress_callback, recipe, exclusion_file, refresh
    ):
        shards = self._all_shard_indices()
        group_rules = {key: value for key, value in rules.items() if key != "source_revision"}
        group_rules["shards_per_partition"] = writer.shards_per_partition
        cache_root = writer.staging.parent / ".prepared-webshart-groups"
        workers = 1
        if (
            self.max_num_samples is None
            and self.dataset_type is not DatasetType.VIDEO
            and self.data_backend.manifest
            and getattr(self.data_backend.dataset, "supports_parallel_metadata_reads", False) is True
        ):
            groups = (len(shards) + writer.shards_per_partition - 1) // writer.shards_per_partition
            workers = max(1, min(groups, self.data_backend.parallel_downloads))

        def jobs():
            for partition, indices in enumerate(batched(shards, writer.shards_per_partition)):
                if self.max_num_samples is not None and statistics["total_processed"] >= self.max_num_samples:
                    break
                yield partition, indices

        def prepare(job, report, stop=None):
            partition, indices = job
            with closing(_read_index(exclusion_file)) if exclusion_file is not None else nullcontext() as exclusions:
                cached = self._partition_cache_path(cache_root, indices, group_rules, exclusions)
                lock = nullcontext()
                if cached is not None:
                    cache_root.mkdir(exist_ok=True)
                    lock = FileLock(str(cached) + ".lock")
                with lock:
                    if stop is not None and stop.is_set():
                        raise CancelledError()
                    if cached is not None and not refresh and cached.is_file():
                        entry = json.loads(cached.read_text())
                        snapshot = snapshot_path(cache_root / "geometry", entry["geometry"])
                        for _ in indices:
                            report()
                        return snapshot, entry["filtering_statistics"]

                    group_statistics = statistics if self.max_num_samples is not None else _empty_filtering_statistics()
                    with writer.stage_partition(partition) as (group_writer, staged):
                        rows = self._scan_rows(
                            (),
                            group_statistics,
                            require_captions,
                            lambda *_: report(),
                            recipe=recipe,
                            shard_indices=indices,
                            stop=stop,
                        )
                        self._write_native_geometry(group_writer, rows, exclusions)
                    if cached is None or group_statistics["skipped"]["error"]:
                        return staged, group_statistics

                    digest = group_writer.digest.hexdigest()
                    snapshot = snapshot_path(cache_root / "geometry", digest)
                    link_snapshot(staged, snapshot)
                    staged.unlink()
                    entry = {"geometry": digest, "filtering_statistics": group_statistics}
                    staged_entry = staged.with_suffix(".json")
                    staged_entry.write_text(json.dumps(entry))
                    os.replace(staged_entry, cached)
                    return snapshot, group_statistics

        def adopt(partition, result):
            snapshot, group_statistics = result
            writer.adopt_partition(partition, snapshot)
            if group_statistics is not statistics:
                statistics["total_processed"] += group_statistics["total_processed"]
                for key, count in group_statistics["skipped"].items():
                    statistics["skipped"][key] += count

        with tqdm(total=len(shards), desc="Processing webshart metadata", leave=False, ncols=100) as progress:
            completed = 0

            def report():
                nonlocal completed
                completed += 1
                progress.update(1)
                if progress_callback is not None:
                    progress_callback(completed, len(shards))

            work = jobs()
            if workers == 1:
                for job in work:
                    adopt(job[0], prepare(job, report))
                return

            events = SimpleQueue()
            stop = Event()
            pending = deque()
            executor = ThreadPoolExecutor(max_workers=workers)

            def submit(job):
                future = executor.submit(prepare, job, lambda: events.put(True), stop)
                future.add_done_callback(lambda _: events.put(False))
                pending.append((job[0], future))

            try:
                for job in islice(work, workers):
                    submit(job)
                while pending:
                    partition, future = pending.popleft()
                    while not future.done():
                        if events.get():
                            report()
                    while not events.empty():
                        if events.get():
                            report()
                    adopt(partition, future.result())
                    for job in islice(work, 1):
                        submit(job)
            finally:
                stop.set()
                executor.shutdown(wait=True, cancel_futures=True)

    def _refresh_native_view(self, config, statistics, require_captions, progress_callback):
        fresh = self.data_backend.open_refresh_source()
        with closing(copy(self)) as staged:
            staged.data_backend = fresh
            staged._snapshot = None
            staged._accepted_geometry = None
            staged._transforms = None
            staged._publish_native_view(
                config, statistics, require_captions, True, progress_callback, previous_pins=self._lookup.shard_revision
            )
        self.close()
        self.data_backend.adopt_refresh_source(fresh)
        self.reload_cache()

    def _publish_native_view(self, config, statistics, require_captions, refresh, progress_callback, *, previous_pins=None):
        public_config = make_public_config_serializable(config)
        geometry_keys = (
            "dataset_type",
            "filter_func",
            "video",
            "crop",
            "crop_aspect",
            "crop_style",
            "crop_aspect_buckets",
            "maximum_image_size",
            "max_upscale_threshold",
            "target_downsample_size",
        )
        shards_per_partition = self.data_backend.prepared_partition_shards
        recipe = self._geometry_recipe(config)
        supports_transform_cache = (
            self.data_backend.format == "parquet"
            and self.dataset_type is not DatasetType.VIDEO
            and (not config.get("crop") or config.get("crop_style") != "face")
            and getattr(self.data_backend.webshart, "TransformCache", None) is not None
            and (refresh or self._published is None or self._published.get("transform_cache_recipe"))
        )
        transform_settings = recipe.cache_settings() if supports_transform_cache else None
        rules = {key: public_config.get(key) for key in geometry_keys}
        if transform_settings is not None:
            previous_settings = (self._published or {}).get("transform_cache_recipe") or {}
            generation = uuid4().hex if refresh else previous_settings.get("generation")
            if generation is not None:
                transform_settings["generation"] = generation
            rules["transform_cache_recipe"] = transform_settings
        rules.update(require_captions=require_captions, caption_key=self.data_backend.caption_key)
        args = self.runtime_args
        rules.update(
            preparation_version=6,
            crop_seed=recipe.seed,
            source_revision=self._source_description().get("source_revision"),
            minimum_num_frames=self.minimum_num_frames,
            maximum_num_frames=self.maximum_num_frames,
            num_frames=self.num_frames,
            bucket_strategy=self.bucket_strategy,
            aspect_bucket_alignment=recipe.sizing.alignment,
            aspect_bucket_rounding=recipe.sizing.rounding,
            framerate=getattr(args, "framerate", None),
            model_family=getattr(args, "model_family", None),
            maximum_canvas_size=getattr(recipe.model, "MAXIMUM_CANVAS_SIZE", None),
            resolution=self.resolution,
            resolution_type=self.resolution_type,
            max_num_samples=self.max_num_samples,
            minimum_image_size=self.minimum_image_size,
        )
        pruning = {
            "repeats": self.repeats,
            "scan_batch_size": self.batch_size,
            "maximum_aspect_ratio": self.maximum_aspect_ratio,
            "minimum_aspect_ratio": self.minimum_aspect_ratio,
            "disable_bucket_pruning": bool(args.disable_bucket_pruning),
        }
        if self.dataset_filter is not None:
            rules["filter_func"] = make_public_config_serializable(self.dataset_filter.config)
        if not config.get("crop"):
            rules["alignment_crop"] = "center-v1"
        rules_revision = sha256(json.dumps({**rules, **pruning}, sort_keys=True).encode()).hexdigest()
        if not refresh and self._published and self._published.get("rules_revision") == rules_revision:
            return
        path = self.data_backend._cache_path(self.metadata_file)
        with stage_geometry(path, shards_per_partition=shards_per_partition) as (writer, staging), ExitStack() as stack:
            stack.enter_context(self._prepare_transforms(transform_settings))
            exclusion_file = None
            exclusion_info = {}
            publication = self.membership_path
            if self._published and (excluded := self._published.get("exclusion_revision")):
                counts = self._published["exclusion_counts"]
                if previous_pins is not None:
                    exclusion_file, excluded, counts = retain_source_exclusions(
                        publication,
                        excluded,
                        staging.parent,
                        shard_of=self.data_backend.shard_of,
                        old_pin=previous_pins,
                        new_pin=self.data_backend.dataset.source_revision_for_shard,
                    )
                else:
                    exclusion_file = exclusion_path(publication, excluded)
                if excluded is not None:
                    exclusion_info = {"exclusion_revision": excluded, "exclusion_counts": counts}
            pin_source = self.data_backend.format == "parquet"
            if shards_per_partition is None:
                rows = self._scan_rows((), statistics, require_captions, progress_callback, recipe=recipe)
                exclusions = (
                    stack.enter_context(closing(_read_index(exclusion_file))) if exclusion_file is not None else None
                )
                self._write_native_geometry(writer, rows, exclusions)
            else:
                self._prepare_native_partitions(
                    writer, rules, statistics, require_captions, progress_callback, recipe, exclusion_file, refresh
                )
            if transform_settings is not None:
                self.flush_prepared_metadata()
            counts = writer.finish()
            for key, size in list(counts.items()):
                minimum_batch = 1 if self.dataset_type is DatasetType.EVAL else self.batch_size
                if (
                    self.minimum_image_size is not None
                    and not pruning["disable_bucket_pruning"]
                    and size * (self.repeats + 1) < minimum_batch
                ):
                    del counts[key]
                elif not self._allows_native_aspect(key, recipe):
                    del counts[key]
            digest = writer.digest.hexdigest()
            writer.db.commit()
            destination = snapshot_path(path, digest)
            expected = self._published.get("view_revision") if self._published else None
            with FileLock(str(publication) + ".publish.lock"):
                if publication.is_file():
                    with publication.open("rb") as file:
                        current = MembershipPages.open(file)
                    current_revision = current.header["view_revision"] if current is not None else None
                    if current_revision != expected:
                        raise ValueError("The accepted Webshart view changed during discovery. Reload before rescanning.")
                if shards_per_partition is not None:
                    writer.publish(path)
                os.replace(staging, destination)
                source = self._source_description()
                revision_inputs = [source.get("source_revision"), digest, counts]
                if transform_settings is not None:
                    revision_inputs.append(json.dumps(transform_settings, sort_keys=True, separators=(",", ":")))
                view_revision = sha256(json.dumps(revision_inputs, separators=(",", ":")).encode()).hexdigest()
                publish_indexed_membership(
                    publication,
                    {
                        **exclusion_info,
                        **source,
                        "view_revision": view_revision,
                        "bucket_counts": counts,
                        "geometry_format": "sqlite-v1",
                        "transform_cache_recipe": transform_settings,
                        "geometry_partition_shards": shards_per_partition,
                        "geometry_name": path.name,
                        "source_pins": pin_source,
                        "source_captions_required": require_captions,
                        "geometry_sha256": digest,
                        "rules_revision": rules_revision,
                        "config": public_config,
                        "filtering_statistics": statistics,
                    },
                )
            if self.bucket_report:
                self.bucket_report.record_bucket_counts("post_refresh", counts)
                self.bucket_report.update_statistics(statistics)
        self.reload_cache()

    def split_buckets_between_processes(self, gradient_accumulation_steps=1, apply_padding=False):
        if self.native_policy:
            self._schedule_padding = apply_padding
            self.read_only = True
            return
        return super().split_buckets_between_processes(gradient_accumulation_steps, apply_padding)

    def published_bucket_counts(self):
        return self._published["bucket_counts"] if self._published else {}

    def __len__(self):
        """
        Returns:
            int: The number of complete batches available across aspect ratio buckets.
        """

        if self.native_policy:
            spec = self.epoch_spec(1, self.batch_size)
            count = self.scheduled_batches(spec)
            if count is None:
                return self.deferred_batch_budget(spec)
            return count

        def repeat_len(bucket):
            return len(bucket) * (self.repeats + 1)

        return sum(
            (repeat_len(bucket) + (self.batch_size - 1)) // self.batch_size
            for bucket in self.aspect_ratio_bucket_indices.values()
            if repeat_len(bucket) >= self.batch_size
        )

    def refresh_buckets(self, rank: int = None):
        self.compute_aspect_ratio_bucket_indices()
        logger.debug("Refreshing webshart buckets for rank %s via data_backend id %s.", rank, self.id)
        return
