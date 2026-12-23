import gc
import hashlib
import logging
import os
import queue
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import batched, chain
from queue import Queue
from threading import Condition, Thread
from typing import Any, Dict, List, Optional, Sequence, TypedDict
from weakref import WeakSet

import torch
from tqdm import tqdm

from simpletuner.helpers.data_backend.base import BaseDataBackend
from simpletuner.helpers.models.common import ModelFoundation, PipelineTypes, TextEmbedCacheKey
from simpletuner.helpers.models.json_caption import structured_caption
from simpletuner.helpers.prompts import PromptHandler
from simpletuner.helpers.training.multi_process import rank_info
from simpletuner.helpers.training.state_tracker import StateTracker
from simpletuner.helpers.training.wrappers import gather_dict_of_tensors_shapes, move_dict_of_tensors_to_device
from simpletuner.helpers.utils.pathing import canonicalize_data_uri
from simpletuner.helpers.webhooks.mixin import WebhookMixin

logger = logging.getLogger("TextEmbeddingCache")
from simpletuner.helpers.training.multi_process import _get_rank as get_rank
from simpletuner.helpers.training.multi_process import should_log

if should_log():
    logger.setLevel(os.environ.get("SIMPLETUNER_LOG_LEVEL", "INFO"))
else:
    logger.setLevel("ERROR")


class PromptCacheRecord(TypedDict, total=False):
    prompt: str
    key: str
    metadata: Dict[str, Any]


class TextEmbeddingCache(WebhookMixin):
    _instances: "WeakSet[TextEmbeddingCache]" = WeakSet()
    text_cache_encode_only = False
    preparation_listing = None

    def __init__(
        self,
        id: str,
        data_backend: BaseDataBackend,
        text_encoders,
        tokenizers,
        accelerator,
        webhook_progress_interval: int = 100,
        cache_dir: str = "cache",
        model_type: str = None,
        prompt_handler: PromptHandler = None,
        write_batch_size: int = 128,
        read_batch_size: int = 25,
        process_queue_size: int = 16,
        text_encoder_batch_size: int = 1,
        max_workers: int = 32,
        model: ModelFoundation = None,
        text_cache_ondemand: bool = False,
        text_cache_disable: bool = False,
        write_budget_bytes: int = 256 * 1024**2,
        text_cache_encode_only: bool = False,
        caption_filter_list: list[str] | str | None = None,
        preparation_listing=None,
    ):
        self.id = id
        if data_backend.id != id:
            raise ValueError(f"TextEmbeddingCache received incorrect data_backend: {data_backend}")
        self.should_abort = False
        self.data_backend = data_backend
        self.text_encoders = text_encoders
        self.tokenizers = tokenizers
        self.accelerator = accelerator
        self.cache_dir = cache_dir
        self.preparation_listing = preparation_listing
        self.model_type = model_type
        self.model = model
        self.caption_filters = PromptHandler.load_caption_filters(caption_filter_list)
        self.text_cache_encode_only = bool(text_cache_encode_only)
        self.text_cache_disable = bool(text_cache_disable) or self.text_cache_encode_only
        self.text_cache_ondemand = bool(text_cache_ondemand) or self.text_cache_disable
        self.pipeline = None
        self.prompt_handler = prompt_handler
        self.write_batch_size = write_batch_size
        self.read_batch_size = read_batch_size
        self.process_queue_size = process_queue_size
        self.write_thread_bar = None
        self.text_encoder_batch_size = max(1, int(text_encoder_batch_size or 1))
        self.max_workers = max_workers
        self.rank_info = rank_info()
        self.key_type = model.text_embed_cache_key() if model is not None else TextEmbedCacheKey.CAPTION
        self._requires_path_based_keys = self.key_type in (
            TextEmbedCacheKey.FILENAME,
            TextEmbedCacheKey.DATASET_AND_FILENAME,
        )
        if self.data_backend.type in {"local", "memory"}:
            self.cache_dir = os.path.abspath(self.cache_dir)
        if not self.text_cache_encode_only:
            self.data_backend.create_directory(self.cache_dir)
        if write_budget_bytes < 1:
            raise ValueError("write_budget_bytes must be positive")
        self.write_budget_bytes = write_budget_bytes
        self.pending_write_bytes = 0
        self.peak_write_bytes = 0
        self._writer_condition = Condition()
        self._closed = False
        self.write_queue = Queue(maxsize=max(1, self.process_queue_size))
        self.write_error_queue = Queue(maxsize=1)
        self.process_write_batches = True
        self.batch_write_thread = None
        if not self.text_cache_disable:
            self.batch_write_thread = Thread(
                target=self.batch_write_embeddings,
                name=f"batch_write_thread_{self.id}",
                daemon=True,
            )
            self.batch_write_thread.start()
        self.webhook_progress_interval = webhook_progress_interval
        self.disabled = False  # whether to skip or not at training time.
        TextEmbeddingCache._instances.add(self)

    @classmethod
    def active_caches(cls) -> list["TextEmbeddingCache"]:
        return [cache for cache in cls._instances if cache is not None]

    def debug_log(self, msg: str):
        logger.debug(f"{self.rank_info}(id={self.id}) {msg}")

    def _num_processes(self) -> int:
        """Return accelerator num_processes as an int with safe fallback."""
        if not self.accelerator:
            return 1
        value = getattr(self.accelerator, "num_processes", 1)
        try:
            return int(value)
        except (TypeError, ValueError):
            return 1

    def _normalize_key_value(self, key_value):
        if key_value is None:
            return ""
        normalized = str(key_value)
        if self.key_type is TextEmbedCacheKey.FILENAME:
            if "://" not in normalized:
                normalized = os.path.normcase(os.path.abspath(os.path.normpath(normalized)))
        elif self.key_type is TextEmbedCacheKey.DATASET_AND_FILENAME:
            dataset_id, separator, data_path = normalized.partition(":")
            if separator:
                normalized = f"{dataset_id}:{canonicalize_data_uri(data_path)}"
        return normalized

    def create_hash(self, key_value, prompt=None, metadata=None, *, filtered=False):
        normalized_key = self._normalize_key_value(key_value)
        model = self.model if self.model is not None else StateTracker.get_model()
        # Precomputed part of the format string
        hash_format = f"-{self.model_type}"

        # Reuse the hash object
        md5_hash = hashlib.md5()
        namespace_fn = getattr(model, "text_embed_cache_namespace", None)
        if namespace_fn is not None:
            namespace = namespace_fn()
            if namespace:
                md5_hash.update(namespace.encode())
                md5_hash.update(b"\0")
        md5_hash.update(str(normalized_key).encode())
        if getattr(model, "FITS_JSON_CAPTIONS", False) and structured_caption(prompt) is not None:
            limit = getattr(model.config, "tokenizer_max_length", None)
            md5_hash.update(f"\0json-caption-v1:{limit}".encode())
        context_key_fn = getattr(model, "text_embed_cache_context_key", None)
        if context_key_fn is not None:
            context_key = context_key_fn(metadata or {}, prompt=prompt)
            if context_key:
                md5_hash.update(b"\0context\0")
                md5_hash.update(context_key.encode())
        # Path keys preserve sample context but are shared by multiline caption alternatives.
        if self._requires_path_based_keys and prompt:
            md5_hash.update(b"\0prompt\0")
            md5_hash.update(str(prompt).encode())
        if filtered:
            md5_hash.update(b"\0caption-filter-v1\0")
            md5_hash.update(prompt.encode())
        # logger.debug(f"Hashing caption: {caption}")
        result = md5_hash.hexdigest() + hash_format
        # logger.debug(f"-> {result}")
        return result

    def _resolve_cache_key_value(self, prompt_record: PromptCacheRecord) -> str:
        # Check if 'key' exists in the record (not just if it's truthy)
        # Empty strings are valid values for dropout captions
        if "key" in prompt_record:
            return prompt_record["key"]

        if self._requires_path_based_keys:
            prompt_identifier = prompt_record.get("prompt")
            raise ValueError(
                "Prompt record is missing 'key' but model requires filename-based text embeddings. "
                f"Record metadata: {prompt_record.get('metadata')} prompt={prompt_identifier}"
            )

        # Check if 'prompt' exists in the record (not just if it's truthy)
        # Empty strings are valid values for dropout captions
        if "prompt" in prompt_record:
            return prompt_record["prompt"]

        raise ValueError("Prompt record is missing both 'key' and 'prompt' values.")

    def _embedding_key(self, prompt_record: PromptCacheRecord, *, is_negative_prompt=False):
        key_value = self._resolve_cache_key_value(prompt_record)
        prompt = prompt_record.get("prompt")
        filtered = bool(self.caption_filters and prompt and not is_negative_prompt)
        if filtered:
            effective = PromptHandler.apply_caption_filters(prompt, self.caption_filters)
            if self.key_type is TextEmbedCacheKey.CAPTION and key_value == prompt:
                key_value = effective
            prompt = effective
        digest = self.create_hash(key_value, prompt=prompt, metadata=prompt_record.get("metadata"), filtered=filtered)
        return digest + ".pt", prompt

    def _embedding_input(self, prompt_record: PromptCacheRecord, *, is_negative_prompt=False):
        filename, prompt = self._embedding_key(prompt_record, is_negative_prompt=is_negative_prompt)
        return os.path.join(self.cache_dir, filename), prompt

    def hash_prompt_with_path(self, prompt_record: PromptCacheRecord):
        return self._embedding_input(prompt_record)[0]

    def hash_prompt(self, prompt_record: PromptCacheRecord):
        return self._embedding_key(prompt_record)[0]

    def _normalize_prompt_records(self, prompts: Optional[Sequence[Any]]) -> List[PromptCacheRecord]:
        normalized: List[PromptCacheRecord] = []
        if prompts is None:
            return normalized
        for entry in prompts:
            if isinstance(entry, dict):
                prompts_for_entry = entry.get("prompt", "")
                metadata = entry.get("metadata") or {}
                prompt_values = prompts_for_entry if isinstance(prompts_for_entry, (list, tuple)) else [prompts_for_entry]
                entry_key = entry.get("key")
                for prompt_index, prompt in enumerate(prompt_values):
                    key_value = entry_key
                    if isinstance(entry_key, (list, tuple)):
                        if len(entry_key) != len(prompt_values):
                            raise ValueError("Prompt record contains multiple prompts but a mismatched number of keys.")
                        key_value = entry_key[prompt_index]
                    if not key_value and self._requires_path_based_keys:
                        dataset_id = metadata.get("data_backend_id")
                        dataset_path = metadata.get("dataset_relative_path") or metadata.get("image_path")
                        if dataset_id and dataset_path:
                            key_value = f"{dataset_id}:{dataset_path}"
                        else:
                            logger.warning(
                                f"{self.rank_info}(id={self.id}) Prompt record missing dataset metadata while "
                                "path-based text embeddings are required. "
                                f"metadata={metadata} prompt='{prompt}'"
                            )
                            key_value = prompt
                    elif not key_value:
                        key_value = prompt
                    normalized.append({"prompt": prompt, "key": key_value, "metadata": metadata})
                continue
            else:
                prompt = entry
                key_value = entry
                metadata = {}
            normalized.append({"prompt": prompt, "key": key_value, "metadata": metadata})
        return normalized

    def _slice_batch_output_for_cache(
        self,
        text_encoder_output: Dict[str, Any],
        batch_index: int,
        batch_size: int,
    ) -> Dict[str, Any]:
        custom_slicer = getattr(self.model, "slice_text_embedding_for_cache", None)
        if callable(custom_slicer):
            custom_output = custom_slicer(text_encoder_output, batch_index, batch_size)
            if custom_output is not None:
                return custom_output

        per_sample_output: Dict[str, Any] = {}
        attention_mask = text_encoder_output.get("attention_mask")
        true_length = None
        if isinstance(attention_mask, torch.Tensor):
            if batch_size == 1 and attention_mask.ndim == 1:
                return text_encoder_output
            if attention_mask.ndim < 2 or attention_mask.shape[0] != batch_size:
                raise ValueError(
                    f"Batched attention_mask shape {tuple(attention_mask.shape)} does not match batch size {batch_size}."
                )
            true_length = int(attention_mask[batch_index].sum().item())

        for key, value in text_encoder_output.items():
            if not isinstance(value, torch.Tensor):
                per_sample_output[key] = value
                continue
            if value.ndim > 0 and value.shape[0] != batch_size and batch_size == 1:
                value = value.unsqueeze(0)
            if value.shape[0] != batch_size:
                raise ValueError(
                    f"Batched text encoder output '{key}' shape {tuple(value.shape)} does not match batch size {batch_size}."
                )
            sample_value = value[batch_index : batch_index + 1]
            if key in {"pooled_prompt_embeds", "negative_pooled_prompt_embeds"} and sample_value.ndim == 2:
                sample_value = sample_value.squeeze(0)
            if true_length is not None and key in {"prompt_embeds", "attention_mask"} and sample_value.ndim >= 2:
                sample_value = sample_value[:, :true_length]
            per_sample_output[key] = sample_value.clone().contiguous()
        return per_sample_output

    def _encode_and_cache_prompt_batch(
        self,
        pending_records: List[PromptCacheRecord],
        pending_filenames: List[str],
        is_negative_prompt: bool = False,
        is_validation: bool = False,
    ) -> None:
        prompts = [record.get("prompt") for record in pending_records]
        prompt_contexts = [record.get("metadata") or {} for record in pending_records]
        text_encoder_output = self._encode_text_batch(
            prompts,
            is_negative_prompt=is_negative_prompt,
            prompt_contexts=prompt_contexts,
            is_validation=is_validation,
        )
        if not isinstance(text_encoder_output, dict):
            raise TypeError(f"encode_text_batch returned {type(text_encoder_output)}; expected a dict.")

        batch_size = len(pending_records)
        for index, filename in enumerate(pending_filenames):
            self.save_to_cache(
                filename,
                self._slice_batch_output_for_cache(text_encoder_output, index, batch_size),
            )

    def _encode_text_batch(
        self,
        prompts: list,
        *,
        is_negative_prompt: bool,
        prompt_contexts: Optional[List[dict]],
        is_validation: bool,
    ):
        had_validation_marker = hasattr(self.model, "_current_prompt_is_validation")
        previous_validation_marker = getattr(self.model, "_current_prompt_is_validation", None)
        self.model._current_prompt_is_validation = bool(is_validation)
        try:
            return self.model.encode_text_batch(
                prompts,
                is_negative_prompt=is_negative_prompt,
                prompt_contexts=prompt_contexts,
            )
        finally:
            if had_validation_marker:
                self.model._current_prompt_is_validation = previous_validation_marker
            else:
                try:
                    delattr(self.model, "_current_prompt_is_validation")
                except AttributeError:
                    pass

    def save_to_cache(self, filename, embeddings):
        """Add write requests to the queue instead of writing directly."""
        if self.text_cache_disable:
            return
        self._queue_packed(filename, self.model.pack_text_embeddings_for_cache(embeddings))

    @staticmethod
    def _packed_bytes(packed):
        # A narrow tensor view can keep its entire backing storage alive.
        if torch.is_tensor(packed):
            return packed.untyped_storage().nbytes()
        if isinstance(packed, dict):
            return sum(TextEmbeddingCache._packed_bytes(child) for child in packed.values())
        if isinstance(packed, (tuple, list)):
            return sum(TextEmbeddingCache._packed_bytes(child) for child in packed)
        if isinstance(packed, (bytes, bytearray)):
            return len(packed)
        return 0

    def _queue_packed(self, filename, packed):
        size = self._packed_bytes(packed)
        with self._writer_condition:
            self._writer_condition.wait_for(
                lambda: self._closed
                or (
                    not self.write_queue.full()
                    and (self.pending_write_bytes == 0 or self.pending_write_bytes + size <= self.write_budget_bytes)
                )
            )
            if self._closed:
                raise RuntimeError("Text embedding cache writer is closed.")
            if not self.batch_write_thread.is_alive():
                self.process_write_batches = True
                self.batch_write_thread = Thread(target=self.batch_write_embeddings, daemon=True)
                self.batch_write_thread.start()
            self.pending_write_bytes += size
            self.peak_write_bytes = max(self.peak_write_bytes, self.pending_write_bytes)
            self.write_queue.put_nowait((packed, filename, size))

    def encode_dropout_caption(self):
        """Encode and cache the dropout (null/empty) caption embedding."""
        # Use a special sentinel key for dropout captions with filename-based cache keys
        # This ensures consistent retrieval during training collation
        key = "__caption_dropout__" if self._requires_path_based_keys else ""
        prompt_record: PromptCacheRecord = {"prompt": "", "key": key, "metadata": {}}
        filename = self.hash_prompt_with_path(prompt_record)
        logger.debug(f"Encoding dropout caption to {filename}")
        dropout_embeds = self.model.encode_dropout_caption()
        self.save_to_cache(filename, dropout_embeds)
        logger.debug(f"Dropout caption encoded and saved to cache")

    def encode_validation_negative_prompt(self, negative_prompt: str):
        """Encode and cache the validation negative prompt embedding."""
        logger.debug(f"Encoding validation negative prompt: {negative_prompt}")
        negative_embeds = self.model.encode_validation_negative_prompt(negative_prompt)

        # Use a special sentinel key for negative prompts with filename-based cache keys
        # This ensures consistent retrieval during validation
        key = f"__validation_negative__{negative_prompt}" if self._requires_path_based_keys else negative_prompt
        prompt_record: PromptCacheRecord = {"prompt": negative_prompt, "key": key, "metadata": {}}
        filename, _ = self._embedding_input(prompt_record, is_negative_prompt=True)

        self.save_to_cache(filename, negative_embeds)
        logger.debug(f"Validation negative prompt encoded and saved to cache")
        return negative_embeds

    def batch_write_embeddings(self):
        """Process write requests in batches."""
        written_elements = 0
        while True:
            try:
                # Block until an item is available or timeout occurs
                first_item = self.write_queue.get(timeout=1)
            except queue.Empty:
                if not self.process_write_batches:
                    logger.debug(f"Exiting batch write thread, no more work to do after writing {written_elements} elements")
                    break
                continue

            batch = [first_item]
            try:
                while not self.write_queue.empty() and len(batch) < self.write_batch_size:
                    logger.debug("Retrieving more items from the queue.")
                    batch.append(self.write_queue.get_nowait())
                    logger.debug(f"Batch now contains {len(batch)} items.")

                self.process_write_batch([(packed, filename) for packed, filename, _ in batch])
                if self.write_thread_bar is not None:
                    self.write_thread_bar.update(len(batch))
                logger.debug("Processed batch write.")
                written_elements += len(batch)
            except Exception as error:
                try:
                    self.write_error_queue.put_nowait(error)
                except queue.Full:
                    pass  # The first failure is reported to the caller.
                logger.exception("An error occurred while writing embeddings to disk.")
            finally:
                completed = len(batch)
                size = sum(entry[2] for entry in batch)
                del first_item, batch
                with self._writer_condition:
                    self.pending_write_bytes -= size
                    self._writer_condition.notify_all()
                for _ in range(completed):
                    self.write_queue.task_done()
        logger.debug("Exiting background batch write thread.")

    def wait_for_pending_writes(self):
        """Wait until every queued cache write has completed."""
        self.write_queue.join()
        first_error = None
        while True:
            try:
                error = self.write_error_queue.get_nowait()
            except queue.Empty:
                break
            if first_error is None:
                first_error = error
        if first_error is not None:
            raise RuntimeError("One or more text embedding cache writes failed.") from first_error

    def process_write_batch(self, batch):
        """Write a batch of embeddings to the cache."""
        logger.debug(f"Writing {len(batch)} items to disk")
        # logger.debug(f"Batch: {batch}")
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = [executor.submit(self.data_backend.torch_save, *args) for args in batch]
            for future in futures:
                future.result()  # Wait for all writes to complete
        logger.debug(f"Completed write batch of {len(batch)} items")

    def load_from_cache(self, filename):
        return self._unpack_cached_embeddings(filename, self.data_backend.torch_load(filename))

    def _unpack_cached_embeddings(self, filename, result):
        # Handle backward compatibility: old cache files stored tuples, new format uses dicts
        if isinstance(result, tuple):
            # Convert old tuple format to new dict format using model's _format_text_embedding
            if hasattr(self.model, "_format_text_embedding"):
                result = self.model._format_text_embedding(result)
            else:
                logger.warning(
                    f"Loaded tuple format from cache but model doesn't have _format_text_embedding method. "
                    f"This cache file may be incompatible: {filename}"
                )
        if self.model is None:
            self.model = StateTracker.get_model()
        return self.model.unpack_text_embeddings_from_cache(result)

    def encode_wan_prompt(
        self,
        text_encoders,
        tokenizers,
        prompt: str,
        is_validation: bool = False,
    ):
        """
        Encode a prompt for a Wan model.

        Args:
            text_encoders: List of text encoders.
            tokenizers: List of tokenizers.
            prompt: The prompt to encode.
            num_images_per_prompt: The number of images to generate per prompt.
            is_validation: Whether the prompt is for validation.

        Returns:
            Tuple of (prompt_embeds, pooled_prompt_embeds).
        """
        if self.model is None:
            raise ValueError("Wan prompt encoding requires an attached model.")
        pipeline = self.model.get_pipeline(
            PipelineTypes.TEXT2IMG,
            load_base_model=False,
            cache_pipeline=False,
        )
        prompt_embeds, masks = pipeline.encode_prompt(
            prompt=prompt,
            device=self.accelerator.device,
            # max_sequence_length=StateTracker.get_args().tokenizer_max_length,
        )

        return prompt_embeds, masks

    @torch.no_grad()
    def read_training_batch(self, entries, *, device=None):
        """Return one unpacked embedding per occurrence and encode cache misses together."""
        records = self._normalize_prompt_records(entries)
        filenames = []
        by_filename = {}
        unique = {}
        for record in records:
            filename, prompt = self._embedding_input(record)
            filenames.append(filename)
            unique.setdefault(filename, {**record, "prompt": prompt})
        cached = (None for _ in unique) if self.text_cache_encode_only else self.data_backend.read_cached_tensors(unique)
        missing = {}
        for (filename, record), result in zip(unique.items(), cached, strict=True):
            if result is not None:
                by_filename[filename] = self._unpack_cached_embeddings(filename, result)
                continue
            if not self.text_cache_ondemand:
                raise FileNotFoundError(
                    f"Missing precomputed text embedding: {filename}. "
                    "Precompute embeddings for every caption alternative or enable text_cache_ondemand."
                )
            if self.model.requires_text_embed_image_context() and not record["metadata"]:
                raise ValueError("On-demand text encoding requires image-context metadata for every missing prompt.")
            missing[filename] = record

        for batch in batched(missing.items(), self.text_encoder_batch_size):
            prompts = [record["prompt"] for _, record in batch]
            if any(prompt is None for prompt in prompts):
                raise ValueError("Cannot encode a training occurrence without a caption.")
            encoded = self._encode_text_batch(
                prompts,
                is_negative_prompt=False,
                prompt_contexts=[record["metadata"] for _, record in batch],
                is_validation=False,
            )
            for index, (filename, _) in enumerate(batch):
                sample = (
                    encoded
                    if self.text_encoder_batch_size == 1
                    else self._slice_batch_output_for_cache(encoded, index, len(batch))
                )
                packed = self.model.pack_text_embeddings_for_cache(sample)
                if not self.text_cache_disable:
                    self._queue_packed(filename, packed)
                by_filename[filename] = self.model.unpack_text_embeddings_from_cache(packed)
        self.wait_for_pending_writes()
        if device is not None:
            by_filename = {key: move_dict_of_tensors_to_device(value, device) for key, value in by_filename.items()}
        return [by_filename[name] for name in filenames]

    def _uncached_records(self, records, *, is_negative_prompt=False, probe=None):
        unique = {}
        for record in records:
            filename, _ = self._embedding_input(record, is_negative_prompt=is_negative_prompt)
            unique.setdefault(filename, record)
        presence = (self.data_backend.bulk_exists if probe is None else probe)(unique)
        for record, present in zip(unique.values(), presence, strict=True):
            if not present:
                yield record

    def precompute_embeddings(
        self,
        prompt_records: Iterable[PromptCacheRecord],
        *,
        batch_size: int = 128,
        progress_callback: Callable[[int], None] | None = None,
    ) -> int:
        """Consume an explicitly partitioned preparation stream using the bound presence lookup."""
        if self.text_cache_encode_only:
            raise ValueError("Text embedding preparation requires a writable cache binding.")
        if self.model is None:
            self.model = StateTracker.get_model()
        if not self.model.uses_text_embeddings_cache():
            self.disabled = True
            return 0
        self.wait_for_pending_writes()
        processed = 0
        if progress_callback is not None:
            progress_callback(processed)
        batches = batched(prompt_records, batch_size)
        first = next(batches, None)
        if first is None:
            return 0
        lookup = self.preparation_listing.open() if self.preparation_listing is not None else nullcontext()
        with lookup as probe:
            for batch in chain((first,), batches):
                pending = []
                for record in self._uncached_records(self._normalize_prompt_records(batch), probe=probe):
                    if self.model.requires_text_embed_image_context() and not record.get("metadata"):
                        raise ValueError("Text embedding preparation requires image-context metadata for every prompt.")
                    pending.append(record)
                if pending:
                    self.compute_prompt_embeddings_with_model(
                        pending,
                        return_concat=False,
                        load_from_cache=False,
                        split_between_processes=False,
                    )
                processed += len(batch)
                if progress_callback is not None:
                    progress_callback(processed)
        self.wait_for_pending_writes()
        return processed

    def compute_embeddings_for_prompts(
        self,
        all_prompts,
        return_concat: bool = True,
        is_validation: bool = False,
        load_from_cache: bool = True,
        is_negative_prompt: bool = False,
        progress_callback=None,
        split_between_processes: bool = True,
    ):
        if self.model is None:
            self.model = StateTracker.get_model()
        if not self.model.uses_text_embeddings_cache():
            self.debug_log(f"Model type {self.model_type} does not use text embed caching.")
            self.disabled = True
            return None
        prompt_records = self._normalize_prompt_records(all_prompts)
        if not prompt_records:
            self.debug_log("No prompt records were provided to text embed cache.")
            return None
        self.debug_log("Initialising text embed calculator...")
        raw_records = prompt_records
        if not return_concat and self.text_cache_encode_only:
            return None
        if not return_concat:
            # Partition before probing the store. Other workers may publish hits during this traversal.
            if split_between_processes and not load_from_cache:
                raw_records = self.split_prompt_records_between_processes(raw_records)
                split_between_processes = False
            raw_records = list(self._uncached_records(raw_records, is_negative_prompt=is_negative_prompt))
            if not raw_records:
                return None
        if self.model.requires_text_embed_image_context() and not load_from_cache:
            contextless_records = [record for record in raw_records if not record.get("metadata")]
            if contextless_records and not is_validation:
                logger.warning(
                    f"{self.rank_info}(id={self.id}) Prompt records require image context but metadata "
                    f"was missing for {len(contextless_records)} entries. "
                    f"Sample record: {contextless_records[0]}"
                )
                if not return_concat:
                    return None
                raw_records = [record for record in raw_records if record.get("metadata")]
                if not raw_records:
                    return None
            elif contextless_records:
                self.debug_log(
                    "Encoding contextless validation prompt(s) for a model that normally requires image metadata."
                )

        output = None
        if self.model is not None:
            output = self.compute_prompt_embeddings_with_model(
                raw_records,
                return_concat=return_concat,
                is_validation=is_validation,
                load_from_cache=load_from_cache,
                is_negative_prompt=is_negative_prompt,
                progress_callback=progress_callback,
                split_between_processes=split_between_processes,
            )
        else:
            raise ValueError(f"No such text encoding backend for model type '{self.model_type}'")
        # logger.debug(f"Returning output: {output}")
        return output

    def split_prompt_records_between_processes(self, prompt_records: List[PromptCacheRecord]):
        with self.accelerator.split_between_processes(prompt_records) as split:
            split_records = split
        self.debug_log(
            f"Before splitting, we had {len(prompt_records)} prompts. After splitting, we have {len(split_records)} entries."
        )
        # # Print the first 5 as a debug log:
        self.debug_log(f"Local unprocessed prompts: {split_records[:5]} (truncated)")
        return split_records

    def compute_prompt_embeddings_with_model(
        self,
        prompt_records: List[PromptCacheRecord] = None,
        return_concat: bool = True,
        is_validation: bool = False,
        load_from_cache: bool = True,
        is_negative_prompt: bool = False,
        progress_callback=None,
        split_between_processes: bool = True,
    ):
        prompt_embeds_all = []
        should_encode = self.text_cache_encode_only or not load_from_cache
        args = StateTracker.get_args()
        records = self._normalize_prompt_records(prompt_records)
        if not records:
            return None
        if not load_from_cache and split_between_processes:
            local_records = self.split_prompt_records_between_processes(records)
        else:
            local_records = records

        if self.webhook_handler is not None:
            last_reported_index = 0
            self.send_progress_update(
                type="init_cache_text_embeds_status_update",
                readable_type="Caching text embeddings",
                progress=0,
                total=len(local_records),
                current=0,
            )

        self.write_thread_bar = tqdm(
            desc="Write embeds to disk",
            leave=False,
            ncols=125,
            disable=return_concat or len(local_records) < 100,
            total=len(local_records),
            position=get_rank(),
        )
        current_idx = -1
        with torch.no_grad():
            text_encoder_output = None
            pending_records: List[PromptCacheRecord] = []
            pending_filenames: List[str] = []
            for record in tqdm(
                local_records,
                desc="Processing prompts",
                disable=return_concat,
                miniters=50,
                leave=False,
                ncols=125,
                position=get_rank() + self._num_processes() + 1,
            ):
                current_idx += 1
                if progress_callback is not None:
                    progress_callback(current_idx + 1, len(local_records))
                filename, prompt = self._embedding_input(record, is_negative_prompt=is_negative_prompt)
                if prompt is None:
                    logger.error(f"Filename {filename} does not have a caption.")
                    continue
                record = {**record, "prompt": prompt}
                encode_current_prompt = should_encode
                if return_concat and load_from_cache and not encode_current_prompt:
                    try:
                        # We attempt to load.
                        text_encoder_output = self.load_from_cache(filename)
                        embed_shapes = gather_dict_of_tensors_shapes(tensors=text_encoder_output)
                        logger.debug(f"Cached text embeds: {embed_shapes}")
                        logger.debug(
                            f"Filename {filename} prompt embeds: {embed_shapes}, keys: {text_encoder_output.keys()}"
                        )
                    except Exception as e:
                        if not self.text_cache_ondemand:
                            logger.error(
                                f"Failed retrieving prompt from cache:"
                                f"\n-> prompt: {prompt}"
                                f"\n-> filename: {filename}"
                                f"\n-> error: {e}"
                                f"\n-> id: {self.id}, data_backend id: {self.data_backend.id}"
                            )
                            raise RuntimeError(
                                "Cache retrieval for text embed file failed. For Webshart or other multi-caption "
                                "datasets, this can mean the existing text embedding cache was generated without every "
                                "caption variant that training can request. Set text_cache_ondemand: true to compute "
                                "missing embeds during training, or clear the text embedding cache and rerun precache. "
                                "Also ensure skip_file_discovery does not contain 'text' and preserve_data_backend_cache "
                                "is disabled or unset."
                            ) from e
                        if self.model.requires_text_embed_image_context() and not record.get("metadata"):
                            raise ValueError(
                                f"Text embed cache miss for '{filename}' cannot be encoded on demand because this "
                                "model requires image-context metadata for every prompt. "
                                f"Prompt: {prompt!r}; text cache id: {self.id}; data backend id: {self.data_backend.id}."
                            ) from e
                        self.debug_log(f"Text embed cache miss for {filename}; encoding on demand.")
                        encode_current_prompt = True
                if encode_current_prompt and not return_concat and self.text_encoder_batch_size > 1:
                    pending_records.append(record)
                    pending_filenames.append(filename)
                    if len(pending_records) >= self.text_encoder_batch_size:
                        self._encode_and_cache_prompt_batch(
                            pending_records,
                            pending_filenames,
                            is_negative_prompt=is_negative_prompt,
                            is_validation=is_validation,
                        )
                        pending_records = []
                        pending_filenames = []
                    continue
                if encode_current_prompt:
                    # If load_from_cache is True, should_encode would be False unless we failed to load.
                    encoder_device = self.text_encoders[0].device if self.text_encoders else "model"
                    self.debug_log(f"Encoding filename {filename} :: device {encoder_device} :: prompt {prompt}")
                    prompt_contexts = [record.get("metadata") or {}]
                    text_encoder_output = self._encode_text_batch(
                        [prompt],
                        is_negative_prompt=is_negative_prompt,
                        prompt_contexts=prompt_contexts,
                        is_validation=is_validation,
                    )
                    text_encoder_output = self.model.pack_text_embeddings_for_cache(text_encoder_output)
                    text_encoder_output = self.model.unpack_text_embeddings_from_cache(text_encoder_output)
                    logger.debug(
                        f"Filename {filename} prompt embeds: {gather_dict_of_tensors_shapes(tensors=text_encoder_output)}, keys: {text_encoder_output.keys()}"
                    )
                    self.debug_log(f"Adding embed to write queue: {filename}")
                    self.save_to_cache(filename, text_encoder_output)

                    if (
                        self.webhook_handler is not None
                        and int(self.write_thread_bar.n % self.webhook_progress_interval) < 10
                    ):
                        self.send_progress_update(
                            type="init_cache_text_embeds_status_update",
                            readable_type="Caching text embeddings",
                            progress=int(current_idx / len(local_records) * 100),
                            total=len(local_records),
                            current=current_idx,
                        )

                    if return_concat:
                        # Cache misses join CPU cache hits; direct encodes stay on the training device.
                        text_encoder_output = move_dict_of_tensors_to_device(
                            tensors=text_encoder_output, device=self.accelerator.device if should_encode else "cpu"
                        )
                    else:
                        # if we're not returning them, we'll just nuke them
                        text_encoder_output = move_dict_of_tensors_to_device(tensors=text_encoder_output, device="meta")
                        del text_encoder_output
                        continue

                if return_concat:
                    prompt_embeds_all.append(text_encoder_output)

            if pending_records:
                self._encode_and_cache_prompt_batch(
                    pending_records,
                    pending_filenames,
                    is_negative_prompt=is_negative_prompt,
                    is_validation=is_validation,
                )

            self.wait_for_pending_writes()

            if self.webhook_handler is not None:
                self.send_progress_update(
                    type="init_cache_text_embeds_status_update",
                    progress=100,
                    total=len(local_records),
                    current=len(local_records),
                    readable_type="Text Embedding Caching Complete",
                )

            # Close the tqdm progress bar after the loop
            self.write_thread_bar.close()

            if not return_concat:
                del prompt_embeds_all
                return

            logger.debug(f"Returning all {(len(prompt_embeds_all))} prompt embeds")
            # If only one embedding, return it directly without concatenation
            if len(prompt_embeds_all) == 1:
                return prompt_embeds_all[0]

            transformed_encoder_output = self.model.collate_prompt_embeds(prompt_embeds_all)
            if transformed_encoder_output:
                return transformed_encoder_output

            # Concatenate multiple embeddings
            if prompt_embeds_all and "prompt_embeds" in prompt_embeds_all[0]:
                all_prompt_embeds = [embed["prompt_embeds"] for embed in prompt_embeds_all]
                text_encoder_output["prompt_embeds"] = torch.cat(all_prompt_embeds, dim=0)
            if prompt_embeds_all and "add_text_embeds" in prompt_embeds_all[0]:
                all_pooled_embeds = [embed["add_text_embeds"] for embed in prompt_embeds_all]
                text_encoder_output["add_text_embeds"] = torch.cat(all_pooled_embeds, dim=0)

        return text_encoder_output

    def finish_preparation(self):
        if self.preparation_listing is not None:
            self.preparation_listing.close()
            self.preparation_listing = None

    def close(self):
        """Drain a job-owned cache and release its writer and model references."""
        with self._writer_condition:
            self._closed = True
            self.process_write_batches = False
            self._writer_condition.notify_all()
        try:
            self.wait_for_pending_writes()
        finally:
            if self.batch_write_thread is not None:
                self.batch_write_thread.join()
            self.finish_preparation()
