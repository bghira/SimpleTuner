import concurrent.futures
import logging
import os
from collections import Counter, defaultdict
from contextlib import nullcontext
from contextvars import copy_context
from copy import copy
from functools import partial
from itertools import repeat
from os import environ

import numpy as np
import torch
from PIL import Image

from simpletuner.helpers.data_backend.dataset_runtime import text_embed_request
from simpletuner.helpers.image_manipulation.pixel_grid import PixelAnalysis
from simpletuner.helpers.image_manipulation.training_sample import TrainingSample
from simpletuner.helpers.metadata.preparation import DatasetViewChangedError
from simpletuner.helpers.models.common import TextEmbedCacheKey
from simpletuner.helpers.training.dynamo import prefetch_encoding_context
from simpletuner.helpers.training.multi_process import _get_rank, rank_info
from simpletuner.helpers.training.state_tracker import StateTracker
from simpletuner.helpers.utils.pathing import normalize_data_path

logger = logging.getLogger("collate_fn")
logger.setLevel(environ.get("SIMPLETUNER_COLLATE_LOG_LEVEL", "INFO") if _get_rank() == 0 else "ERROR")
rank_text = rank_info()
from torchvision.transforms import ToTensor

# Convert PIL Image to PyTorch Tensor
to_tensor = ToTensor()

# Conditioning type categories for routing
REFERENCE_CONDITIONING_TYPES = {"reference_strict", "reference_loose"}
MASK_CONDITIONING_TYPES = {"mask", "segmentation"}


def _flow_dpo_requires_reference_latents() -> bool:
    method = StateTracker.get_distillation_method()
    if method is None:
        method = getattr(StateTracker.get_args(), "distillation_method", None)
    method = getattr(method, "value", method)
    return isinstance(method, str) and method.lower() == "flow_dpo"


def _distillation_training_batch_requirements() -> set[str]:
    method = getattr(StateTracker.get_args(), "distillation_method", None)
    if method is None:
        method = StateTracker.get_distillation_method()
    method = getattr(method, "value", method)
    if method in (None, "", "none"):
        return set()

    from simpletuner.helpers.distillation.factory import DistillerFactory

    return DistillerFactory.training_batch_requirements(
        method,
        {"distillation_config": getattr(StateTracker.get_args(), "distillation_config", {})},
    )


def debug_log(msg: str):
    logger.debug(f"{rank_text}{msg}")


def compute_time_ids(
    intermediary_size: tuple,
    target_size: tuple,
    weight_dtype,
    vae_downscale_factor: int = 8,
    crop_coordinates: list = None,
):
    if intermediary_size is None or target_size is None:
        raise Exception(
            f"Cannot continue, the intermediary_size or target_size were not provided: {intermediary_size}, {target_size}"
        )
    logger.debug(
        f"Computing time ids for:" f"\n-> intermediary_size = {intermediary_size}" f"\n-> target_size = {target_size}"
    )
    # The dimensions of tensors are "transposed", as:
    # (batch_size, height, width)
    # An image would look like:
    # (width, height)
    # SDXL conditions are:
    # [h, w, h, w, h, w]
    original_width = intermediary_size[0]
    original_height = intermediary_size[1]
    target_width = int(target_size[2] * vae_downscale_factor)
    target_height = int(target_size[1] * vae_downscale_factor)
    final_target_size = (target_height, target_width)
    if original_width is None:
        raise ValueError("Original width must be specified.")
    if original_height is None:
        raise ValueError("Original height must be specified.")
    if crop_coordinates is None:
        raise ValueError("Crop coordinates were not collected during collate.")
    if StateTracker.is_sdxl_refiner():
        fake_aesthetic_score = StateTracker.get_args().data_aesthetic_score
        add_time_ids = list((original_height, original_width) + tuple(crop_coordinates) + (fake_aesthetic_score,))
    else:
        add_time_ids = list((original_height, original_width) + tuple(crop_coordinates) + final_target_size)

    add_time_ids = torch.tensor([add_time_ids], dtype=weight_dtype)
    logger.debug(f"compute_time_ids returning {add_time_ids.shape} shaped time ids: {add_time_ids}")
    return add_time_ids


def extract_filepaths(examples):
    filepaths = []
    for example in examples:
        filepaths.append(example["image_path"])
    return filepaths


def describe_missing_conditioning_pairs(
    examples,
    conditioning_examples,
    conditioning_backends,
    training_backend_id,
    training_root=None,
):
    if not examples or not conditioning_backends or not training_backend_id:
        return []
    if any(example.get("data_backend_id") != training_backend_id for example in examples):
        return ["Unable to list missing pairs because multiple training data backends are present in the batch."]

    expected_counter = Counter()
    for example in examples:
        identifier = normalize_data_path(example.get("image_path"), training_root)
        if identifier is not None:
            expected_counter[identifier] += 1
    if not expected_counter:
        return []

    actual_counts = defaultdict(Counter)
    resolution_errors = []
    for cond_example in conditioning_examples:
        backend_id = getattr(cond_example, "_source_dataset_id", getattr(cond_example, "data_backend_id", None))
        if backend_id is None:
            continue
        identifier = None
        if hasattr(cond_example, "training_sample_path"):
            try:
                identifier = normalize_data_path(
                    cond_example.training_sample_path(training_backend_id),
                    training_root,
                )
            except Exception as exc:
                resolution_errors.append(
                    f"{backend_id}: failed to resolve training pair for "
                    f"{getattr(cond_example, '_image_path', 'unknown')}: {exc}"
                )
        if identifier is not None:
            actual_counts[backend_id][identifier] += 1

    messages = []
    for backend_cfg in conditioning_backends:
        backend_id = backend_cfg.get("id")
        backend_actual = actual_counts.get(backend_id, Counter())
        missing_paths = []
        for identifier, expected_count in expected_counter.items():
            actual_count = backend_actual.get(identifier, 0)
            if actual_count < expected_count:
                missing_paths.extend([identifier] * (expected_count - actual_count))
        if missing_paths:
            preview = ", ".join(missing_paths[:3])
            if len(missing_paths) > 3:
                preview += ", ..."
            messages.append(f"{backend_id} missing {len(missing_paths)} pair(s): {preview}")

    messages.extend(resolution_errors)
    return messages


def fetch_latent(fp, data_backend_id: str, vae_cache, view=None):
    """Worker method to fetch latent for a single image."""
    debug_log(f" -> pull latents for fp {fp} from cache via data backend {data_backend_id}")
    latent = vae_cache.retrieve_from_cache(fp, view=view)

    # Move to CPU and pin memory if it's not on the GPU
    if not torch.backends.mps.is_available():
        debug_log(" -> push latents to GPU via pinned memory")
        if isinstance(latent, dict):
            latent["latents"] = latent["latents"].to("cpu").pin_memory()
        else:
            latent = latent.to("cpu").pin_memory()
    return latent


def pixel_batch(filepaths, data_backend_id: str, model, *, dataset=None, view=None, decoded_images=None, grid_examples=None):
    """Stack normalised pixel tensors for models without an autoencoder."""
    if dataset is None:
        dataset = StateTracker.get_dataset(data_backend_id)
    pixels = []
    fields = ("image", "metadata") if decoded_images is None else ("metadata",)
    records = dataset.read_samples(filepaths, fields=fields, view=view)
    for index, record in enumerate(records):
        image = record.pop("image") if decoded_images is None else decoded_images[record["image_path"]]
        if grid_examples is not None:
            example = grid_examples[index]
            if example.get("prepared_geometry"):
                record = {**record, **{key: example[key] for key in _REQUIRED_GEOMETRY_KEYS}, "prepared_geometry": True}
        sample = TrainingSample(
            image=image,
            image_path=record["image_path"],
            image_metadata=record,
            data_backend_id=data_backend_id,
            data_backend_config=dataset.config,
            model=model,
        )
        if grid_examples is not None:
            metadata = example.get("json_metadata") or {}
            size = PixelAnalysis.label(example)
            if size is None:
                size = PixelAnalysis.label(record)
            if size is None:
                size = dataset.config.get("pixel_size")
            # A one-pixel cell has no grid phase to preserve during resizing.
            if type(size) is not int or size != 1:
                size, geometry = sample.align_pixel_grid(size)
                example.update(geometry)
            example["json_metadata"] = {**metadata, "pixel_size": size}
        pixels.append(sample.prepare(return_tensor=True).image)
    return torch.stack(pixels).to(memory_format=torch.contiguous_format).float()


_REQUIRED_GEOMETRY_KEYS = (
    "original_size",
    "target_size",
    "intermediary_size",
    "crop_coordinates",
    "aspect_ratio",
)


def _build_training_sample_for_conditioning(training_ref, example, dataset, model, view) -> TrainingSample:
    if isinstance(example, TrainingSample) and not example.image_metadata:
        return example
    metadata = example if isinstance(example, dict) else getattr(example, "image_metadata", None)
    image = None
    if not metadata or any(metadata.get(key) is None for key in _REQUIRED_GEOMETRY_KEYS):
        if not training_ref:
            raise ValueError("Training sample path was not provided for conditioning alignment.")
        (metadata,) = dataset.read_samples([training_ref], fields=("image", "metadata"), view=view)
        image = metadata.pop("image")
    return TrainingSample(
        image=image,
        data_backend_id=dataset.id,
        image_metadata=metadata.copy(),
        image_path=metadata.get("image_path", training_ref),
        data_backend_config=dataset.config,
        model=model,
    )


def fetch_conditioning_pixel_values(pair, dataset, model, view):
    reference, training_ref, example = pair
    source = _build_training_sample_for_conditioning(training_ref, example, dataset, model, view)
    is_aligned = reference.conditioning_type in MASK_CONDITIONING_TYPES or reference.conditioning_type == "controlnet"
    if is_aligned and source.valid_metadata:
        source.image_metadata["prepared_geometry"] = True
    sample = TrainingSample(
        image=copy(reference.image),
        data_backend_id=reference.data_backend_id,
        image_metadata=reference.image_metadata.copy(),
        image_path=reference.image_path(basename_only=False),
        data_backend_config=dataset.config if is_aligned else reference.data_backend_config,
        conditioning_type=reference.conditioning_type,
        model=model,
    )
    if model is not None and getattr(model, "_is_i2v_like_flavour", lambda: False)():
        sample.transforms = model.get_transforms(dataset_type="image")
    return sample.prepare_like(source, return_tensor=True).image


def conditioning_pixels(pairs, *, dataset, model, view=None):
    """Apply source occurrence geometry to the already loaded conditioning pixels."""
    with concurrent.futures.ThreadPoolExecutor() as executor:
        pixels = list(executor.map(fetch_conditioning_pixel_values, pairs, repeat(dataset), repeat(model), repeat(view)))
    return torch.stack(pixels).to(memory_format=torch.contiguous_format).float()


def compute_latents(
    filepaths,
    data_backend_id: str,
    model,
    *,
    vae_cache=None,
    dataset=None,
    view=None,
    decoded_images=None,
    grid_examples=None,
):
    # Use a thread pool to fetch latents concurrently
    try:
        extra = {"decoded_images": decoded_images} if decoded_images is not None else {}
        if getattr(model, "AUTOENCODER_CLASS", None) is None:
            if grid_examples is not None:
                extra["grid_examples"] = grid_examples
            return pixel_batch(filepaths, data_backend_id, model, dataset=dataset, view=view, **extra)
        if vae_cache is None:
            if dataset is None:
                dataset = StateTracker.get_dataset(data_backend_id)
            vae_cache = dataset.vae_cache
        if vae_cache is None:
            raise ValueError(f"Dataset {data_backend_id} has no VAE cache for this batch.")
        if getattr(vae_cache, "vae_cache_ondemand", False):
            latents = vae_cache.encode_images([None] * len(filepaths), filepaths, view=view, **extra)
        else:
            with concurrent.futures.ThreadPoolExecutor() as executor:
                latents = list(
                    executor.map(
                        fetch_latent,
                        filepaths,
                        [data_backend_id] * len(filepaths),
                        [vae_cache] * len(filepaths),
                        [view] * len(filepaths),
                    )
                )
    except Exception as e:
        logger.error(f"(id={data_backend_id}) Error while computing latents: {e}")
        raise

    return latents


def _training_text_request(prompt_entry, text_embed_cache, model=None):
    """Resolve the store and key for an occurrence, including caption dropout."""
    if not isinstance(prompt_entry, dict):
        prompt_entry = {"prompt": prompt_entry, "key": prompt_entry, "metadata": {}}
    prompt_value = prompt_entry.get("prompt")
    if not prompt_value:
        active_model = model if model is not None else getattr(text_embed_cache, "model", None)
        if getattr(active_model, "uses_image_context_dropout_caption_cache", lambda: False)() is True:
            return text_embed_cache, prompt_entry
        # The global dropout caption is prepared once in the default store.
        text_embed_cache = StateTracker.get_default_text_embed_cache()
        # Use sentinel key for filename-based caches to match encode_dropout_caption()
        cache_model = model if model is not None else getattr(text_embed_cache, "model", None)
        use_dropout_sentinel = getattr(cache_model, "use_text_cache_dropout_sentinel", lambda: True)()
        if text_embed_cache._requires_path_based_keys and use_dropout_sentinel:
            prompt_entry = {**prompt_entry, "key": "__caption_dropout__"}
            if not text_embed_cache.text_cache_ondemand:
                # Precompute writes the global sentinel without sample context.
                prompt_entry["metadata"] = {}
        debug_log(
            f"Hashing caption '{prompt_value}' on text embed cache: {text_embed_cache.id} using data backend {text_embed_cache.data_backend.id}"
        )
    return text_embed_cache, prompt_entry


def compute_prompt_embeddings(prompt_entries, text_embed_cache, model):
    """Read and collate one embedding per occurrence through the bound stores."""
    requests = [_training_text_request(entry, text_embed_cache, model) for entry in prompt_entries]
    text_encoder_output = [None] * len(requests)
    positions_by_store = defaultdict(list)
    for index, (store, _) in enumerate(requests):
        positions_by_store[store].append(index)
    # Keep precomputed training batches on the host as before. Mixed batches
    # need a common device as the encoder may return accelerator tensors.
    device = next((store.accelerator.device for store in positions_by_store if store.text_cache_ondemand), None)
    for store, positions in positions_by_store.items():
        outputs = store.read_training_batch([requests[index][1] for index in positions], device=device)
        for index, output in zip(positions, outputs, strict=True):
            text_encoder_output[index] = output

    def _collate_tensors(tensors):
        """
        Intelligently collate a list of tensors, handling both 2D and 3D cases.

        - If tensors are 2D [seq, dim], stack to get [batch, seq, dim]
        - If tensors are 3D [1, seq, dim], concatenate along dim=0 to get [batch, seq, dim]
        - If tensors have inconsistent dimensions, normalize them first
        """
        tensors = [tensor for tensor in tensors if tensor is not None]
        if not tensors:
            return None

        first_tensor = tensors[0]
        dims = first_tensor.dim()

        # Check if all tensors have the same number of dimensions
        all_same_dims = all(t.dim() == dims for t in tensors)

        if dims == 2:
            # 2D tensors: [seq, dim] - use stack
            return torch.stack(tensors)
        elif dims == 3 and all_same_dims:
            # 3D tensors: [batch, seq, dim] - use cat along batch dimension
            # This handles cached embeddings that already include batch dimension
            return torch.cat(tensors, dim=0)
        elif dims == 1:
            # 1D tensors - use stack
            return torch.stack(tensors)
        else:
            # Mixed dimensions - normalize to 3D then concatenate
            normalized = []
            for t in tensors:
                if t.dim() == 2:
                    # Add batch dimension
                    normalized.append(t.unsqueeze(0))
                elif t.dim() == 3:
                    normalized.append(t)
                elif t.dim() == 1:
                    # Add batch dimension
                    normalized.append(t.unsqueeze(0))
                else:
                    raise ValueError(f"Unexpected tensor dimension: {t.dim()} with shape {t.shape}")
            return torch.cat(normalized, dim=0)

    # Is there a better way to do this?
    transformed_encoder_output = model.collate_prompt_embeds(text_encoder_output)
    if transformed_encoder_output == {}:
        if "prompt_embeds" in text_encoder_output[0]:
            transformed_encoder_output["prompt_embeds"] = _collate_tensors([t["prompt_embeds"] for t in text_encoder_output])
        if "pooled_prompt_embeds" in text_encoder_output[0]:
            transformed_encoder_output["pooled_prompt_embeds"] = _collate_tensors(
                [t["pooled_prompt_embeds"] for t in text_encoder_output]
            )
        # compatibility for old style
        if "attention_mask" in text_encoder_output[0]:
            transformed_encoder_output["attention_masks"] = _collate_tensors(
                [t["attention_mask"] for t in text_encoder_output]
            )
        if "prompt_attention_mask" in text_encoder_output[0]:
            transformed_encoder_output["attention_masks"] = _collate_tensors(
                [t["prompt_attention_mask"] for t in text_encoder_output]
            )
        # new style
        if "attention_masks" in text_encoder_output[0]:
            transformed_encoder_output["attention_masks"] = _collate_tensors(
                [t["attention_masks"] for t in text_encoder_output]
            )

        if "time_ids" in text_encoder_output[0]:
            transformed_encoder_output["time_ids"] = _collate_tensors([t["time_ids"] for t in text_encoder_output])

    if transformed_encoder_output == {}:
        raise Exception(f"Could not compute text encoder output: {text_encoder_output}")

    logger.debug(f"Transformed text encoder output: {transformed_encoder_output.keys()}")
    return transformed_encoder_output


def gather_conditional_pixart_size_features(examples, latents, weight_dtype):
    bsz = len(examples)
    # 1/8th scale VAE
    LATENT_COMPRESSION_F = 8
    batch_height = latents.shape[2] * LATENT_COMPRESSION_F
    batch_width = latents.shape[3] * LATENT_COMPRESSION_F
    resolution = torch.tensor([batch_height, batch_width]).repeat(bsz, 1)
    aspect_ratio = torch.tensor([float(batch_height / batch_width)]).repeat(bsz, 1)
    resolution = resolution.to(dtype=weight_dtype, device=StateTracker.get_accelerator().device)
    aspect_ratio = aspect_ratio.to(dtype=weight_dtype, device=StateTracker.get_accelerator().device)

    return {"resolution": resolution, "aspect_ratio": aspect_ratio}


def gather_conditional_sdxl_size_features(examples, latents, weight_dtype):
    batch_time_ids_list = []
    if len(examples) != len(latents):
        raise ValueError(f"Number of examples ({len(examples)}) and latents ({len(latents)}) must match.")

    for idx, example in enumerate(examples):
        # Compute time IDs for all examples
        # - We use the intermediary size as the original size for SDXL.
        # - This is because we first resize to intermediary_size before cropping.
        time_ids = compute_time_ids(
            intermediary_size=tuple(example.get("intermediary_size", example.get("original_size"))),
            target_size=latents[idx].shape,
            crop_coordinates=example["crop_coordinates"],
            weight_dtype=weight_dtype,
        )

        # Overwrite with zeros if conditioning is to be dropped
        if example["drop_conditioning"]:
            time_ids = torch.zeros_like(time_ids)

        batch_time_ids_list.append(time_ids)

    return torch.stack(batch_time_ids_list, dim=0)


def check_latent_shapes(latents, filepaths, data_backend_id, batch, is_conditioning=False, *, vae_cache=None, view=None):
    # Validate shapes
    test_shape = latents[0].shape
    # 5D tensors (B, F, C, H, W) are for LTX Video currently, and we'll just test the C, H, W shape
    if len(test_shape) == 5:
        test_shape = test_shape[1:]

    # For conditioning latents with multiple backends, we might have different aspect ratios
    # Only enforce same aspect ratio for training latents
    if not is_conditioning:
        # Check all "aspect_ratio" values and raise error if any differ
        first_aspect_ratio = None
        for example in batch:
            aspect_ratio = None
            if isinstance(example, dict):
                aspect_ratio = example.get("aspect_ratio")
            elif isinstance(example, TrainingSample):
                if hasattr(example, "aspect_ratio"):
                    aspect_ratio = example.aspect_ratio
            if first_aspect_ratio is None and aspect_ratio is not None:
                first_aspect_ratio = aspect_ratio
            if aspect_ratio is not None and first_aspect_ratio is not None and aspect_ratio != first_aspect_ratio:
                error_msg = f"(id=({data_backend_id}) Aspect ratio mismatch: {aspect_ratio} != {first_aspect_ratio}"
                logger.error(error_msg)
                logger.error(f"Erroneous batch: {batch}")
                raise ValueError(error_msg)

    # Rest of the validation remains the same
    for idx, latent in enumerate(latents):
        if latent is None:
            logger.debug(f"Error batch: {batch}")
            error_msg = f"(id={data_backend_id}) File {filepaths[idx]} latent is None."
            logger.error(error_msg)
            raise ValueError(error_msg)
        if torch.isnan(latent).any() or torch.isinf(latent).any():
            cache = StateTracker.get_dataset(data_backend_id).vae_cache if vae_cache is None else vae_cache
            cache_filepath, _ = cache.generate_vae_cache_filename(filepaths[idx], view=view)
            cache.cache_data_backend.delete(cache_filepath)
            raise ValueError(f"(id={data_backend_id}) Deleted cache file {cache_filepath}: contains NaN or Inf values")

        # For conditioning latents, allow different shapes
        if not is_conditioning:
            if len(latent.shape) == 5:
                if latent.shape[1:] != test_shape:
                    raise ValueError(
                        f"(id={data_backend_id}) File {filepaths[idx]} latent shape mismatch: {latent.shape[1:]} != {test_shape}"
                    )
            elif latent.shape != test_shape:
                raise ValueError(
                    f"(id={data_backend_id}) File {filepaths[idx]} latent shape mismatch: {latent.shape} != {test_shape}"
                )

    # Don't stack if shapes differ (for conditioning with multiple aspect ratios)
    if is_conditioning and len(set(_latent.shape for _latent in latents)) > 1:
        # Return list of tensors instead of stacked tensor
        return [_latent.to(StateTracker.get_accelerator().device) for _latent in latents]
    else:
        # Stack normally if all shapes match
        return torch.stack(
            [_latent.to(StateTracker.get_accelerator().device) for _latent in latents],
            dim=0,
        )


def collate_fn(batch, *, dataset=None):
    if len(batch) != 1:
        raise ValueError("This trainer is not designed to handle multiple batches in a single collate.")
    debug_log("Begin collate_fn on batch")

    # SDXL Dropout
    dropout_probability = StateTracker.get_args().caption_dropout_probability
    batch = batch[0]
    examples = batch["training_samples"]
    continuation = examples[0].get("dataset_continuation") if examples else None
    dropout_seed = examples[0].get("caption_dropout_seed") if examples else None
    random_dropout = np.random.default_rng(dropout_seed).random if dropout_seed is not None else np.random.rand
    conditioning_examples = batch["conditioning_samples"]
    has_conditioning_captions = False
    if any([sample.caption is not None for sample in conditioning_examples]):
        # we can use the conditioning captions instead of the principle captions, since they're available.
        has_conditioning_captions = True
    is_regularisation_data = batch.get("is_regularisation_data", False)
    is_i2v_data = batch.get("is_i2v_data", False)
    controlnet_enabled = StateTracker.get_args().controlnet
    if controlnet_enabled and len(examples) != len(conditioning_examples):
        raise ValueError(
            "Number of training samples and conditioning samples must match for ControlNet."
            f"\n-> Training samples: {examples}"
            f"\n-> Conditioning samples: {conditioning_examples}"
        )

    # Randomly drop captions/conditioning based on dropout_probability
    data_backend_id = None
    for example in examples:
        data_backend_id = example["data_backend_id"]
        if dropout_probability is not None and dropout_probability > 0 and random_dropout() < dropout_probability:
            example["instance_prompt_text"] = ""  # Drop caption
            example["drop_conditioning"] = True  # Flag to drop conditioning
        else:
            example["drop_conditioning"] = False

    assert isinstance(data_backend_id, str)
    batch_backend_id = data_backend_id
    debug_log("Extract filepaths")
    filepaths = extract_filepaths(examples)
    if dataset is None:
        dataset = StateTracker.get_dataset(batch_backend_id)
    source_config = dataset.config
    dataset_type = source_config["dataset_type"]
    training_data_root = source_config.get("instance_data_dir")
    references = {item.id: item for item in dataset.conditioning_datasets}
    conditioning_ids = tuple(references)

    is_audio_only = dataset_type == "audio" and bool(source_config.get("audio", {}).get("audio_only", False))

    model = StateTracker.get_model()
    uses_audio_tokens = False
    if model is not None:
        try:
            audio_token_flag = model.uses_audio_tokens()
            if isinstance(audio_token_flag, (bool, np.bool_)):
                uses_audio_tokens = bool(audio_token_flag)
            else:
                uses_audio_tokens = False
        except AttributeError:
            uses_audio_tokens = False
    if uses_audio_tokens:
        token_payload = model.collate_audio_tokens(examples)
        if not isinstance(token_payload, dict):
            raise ValueError("collate_audio_tokens must return a dictionary payload.")
        token_payload["data_backend_id"] = batch_backend_id
        if continuation is not None:
            token_payload["dataset_continuation"] = continuation
        token_payload.setdefault("prompts", None)
        token_payload["is_regularisation_data"] = is_regularisation_data
        token_payload["is_i2v_data"] = is_i2v_data
        return token_payload

    uses_text_embeddings_cache = True
    if model is not None:
        try:
            uses_text_embeddings_cache = bool(model.uses_text_embeddings_cache())
        except AttributeError:
            uses_text_embeddings_cache = True

    debug_log("Compute latents")
    view = examples[0].get("dataset_read_view")
    inputs = {}
    if "decoded_training_image" in examples[0]:
        inputs["decoded_images"] = {record["image_path"]: record.pop("decoded_training_image") for record in examples}
    grid_required = getattr(model, "requires_pixel_size", False) is True
    if grid_required:
        examples = [record.copy() for record in examples]
        inputs["grid_examples"] = examples
    prepare_latents = partial(
        compute_latents,
        filepaths,
        batch_backend_id,
        model,
        vae_cache=dataset.vae_cache,
        dataset=dataset,
        view=view,
        **inputs,
    )
    text_embed_cache = dataset.text_embed_cache if uses_text_embeddings_cache else None
    overlap_pixels = (
        getattr(model, "SUPPORTS_PARALLEL_PIXEL_PREPARATION", False) is True
        and getattr(StateTracker.get_args(), "dataloader_prefetch", False)
        and dataset_type == "image"
        and not source_config.get("crop", False)
        and not conditioning_examples
        and not references
        and not model.requires_text_embed_image_context()
        and text_embed_cache is not None
        and not text_embed_cache.disabled
        and text_embed_cache.text_cache_encode_only
    )
    batch_data = None if overlap_pixels else prepare_latents()
    latent_metadata = None
    if batch_data is not None and isinstance(batch_data[0], dict):
        latent_metadata = []
        for idx, entry in enumerate(batch_data):
            metadata_entry = {k: v for k, v in entry.items() if k != "latents"}
            metadata_entry.setdefault("filepath", filepaths[idx])
            metadata_entry.setdefault("data_backend_id", examples[idx]["data_backend_id"])
            latent_metadata.append(metadata_entry)
        latent_batch = [v["latents"] for v in batch_data]
    else:
        latent_batch = batch_data
        # Fallback: collect metadata so audio models (e.g. ACE-Step) can build attention masks from lengths.
        if latent_metadata is None and StateTracker.get_args().model_family == "ace_step":
            latent_metadata = []
            for path, record in zip(filepaths, dataset.read_samples(filepaths, view=view), strict=True):
                record.setdefault("filepath", path)
                record.setdefault("data_backend_id", batch_backend_id)
                latent_metadata.append(record)
    pixel_space = getattr(model, "AUTOENCODER_CLASS", None) is None
    if not pixel_space:
        debug_log("Check latents")
        latent_batch = check_latent_shapes(
            latent_batch, filepaths, batch_backend_id, examples, vae_cache=dataset.vae_cache, view=view
        )

    conditioning_image_embeds = None
    conditioning_captions = [
        (
            sample.caption
            if getattr(sample, "caption", None)
            else getattr(sample, "image_metadata", {}).get("instance_prompt_text", "")
        )
        for sample in conditioning_examples
    ]
    if model.requires_conditioning_image_embeds():

        def _prepare_embed_tensor(embed_tensor):
            if isinstance(embed_tensor, dict):
                processed_entry = {}
                for key, value in embed_tensor.items():
                    if torch.is_tensor(value) and not torch.backends.mps.is_available():
                        processed_entry[key] = value.to("cpu").pin_memory()
                    else:
                        processed_entry[key] = value
                return processed_entry
            if torch.is_tensor(embed_tensor) and not torch.backends.mps.is_available():
                return embed_tensor.to("cpu").pin_memory()
            return embed_tensor

        embed_tensors = []
        use_reference_embeds = bool(
            conditioning_examples and getattr(model, "conditioning_image_embeds_use_reference_dataset", lambda: False)()
        )
        if use_reference_embeds:
            for sample, caption in zip(conditioning_examples, conditioning_captions):
                cache = references[sample.data_backend_id].conditioning_image_embed_cache
                if cache is None:
                    raise ValueError(
                        f"Conditioning dataset {sample.data_backend_id} is missing a conditioning image embed cache."
                    )
                embed_tensor = cache.retrieve_from_cache(sample.image_path(basename_only=False), caption=caption or None)
                embed_tensors.append(_prepare_embed_tensor(embed_tensor))
        else:
            cache = dataset.conditioning_image_embed_cache
            if cache is None:
                raise ValueError("Conditioning image embed cache is required but was not configured.")
            for path in filepaths:
                embed_tensor = cache.retrieve_from_cache(path, caption=None)
                embed_tensors.append(_prepare_embed_tensor(embed_tensor))

        if embed_tensors:
            if isinstance(embed_tensors[0], dict):
                conditioning_image_embeds = embed_tensors
            else:
                conditioning_image_embeds = torch.stack(embed_tensors, dim=0)

    conditioning_pairs_by_backend: dict[str, list[tuple[TrainingSample, str, dict | TrainingSample]]] = defaultdict(list)
    conditioning_indices_by_backend: dict[str, list[int]] = defaultdict(list)
    conditioning_types_by_backend: dict[str, str] = {}
    conditioning_type = None
    loss_mask_type = None
    conditioning_pixel_values = None
    conditioning_latents = None
    conditioning_latents_type = None
    conditioning_latents_sample_indices = None
    reference_pixels = {}

    sampling_mode = getattr(StateTracker.get_args(), "conditioning_multidataset_sampling", "combined")
    is_combined_mode = sampling_mode == "combined"
    is_random_mode = sampling_mode == "random" and len(conditioning_ids) > 1
    if len(conditioning_examples) > 0:
        # check the # of conditioning backends
        logger.debug(f"Found {len(conditioning_examples)} conditioning examples.")

        # In "random" mode with multiple backends, only ONE conditioning sample per training example
        # In "combined" mode, one sample from EACH backend per training example
        if is_random_mode:
            expected_conditioning_total = len(examples)
        else:
            expected_conditioning_total = len(examples) * len(conditioning_ids)
        if len(conditioning_examples) != expected_conditioning_total:
            missing_pairs = describe_missing_conditioning_pairs(
                examples,
                conditioning_examples,
                [{"id": key} for key in conditioning_ids],
                data_backend_id,
                training_data_root,
            )
            detail_suffix = ""
            if missing_pairs:
                preview = "; ".join(missing_pairs[:3])
                if len(missing_pairs) > 3:
                    preview += "; ..."
                detail_suffix = f" Missing pairs: {preview}"
            raise ValueError(
                "Each conditioning backend must supply one sample per training example "
                f"(expected {expected_conditioning_total}, got {len(conditioning_examples)})."
                f"{detail_suffix}"
            )

        normalized_training_examples: dict[str, list[tuple[int, dict | TrainingSample]]] = defaultdict(list)
        for index, training_example in enumerate(examples):
            training_image_path = (
                training_example.get("image_path")
                if isinstance(training_example, dict)
                else getattr(training_example, "image_path", None)
            )
            identifier = normalize_data_path(training_image_path, training_data_root)
            if identifier:
                normalized_training_examples[identifier].append((index, training_example))

        occurrence_positions = Counter()

        def _next_training_example_for_path(match_path: str, backend_id: str):
            if not match_path:
                return None
            candidates = [match_path]
            stripped = match_path.lstrip("/\\")
            if stripped and stripped != match_path:
                candidates.append(stripped)
            if training_data_root and stripped:
                joined = os.path.join(training_data_root, stripped)
                candidates.append(joined)
            seen_keys = set()
            for candidate in candidates:
                normalized_candidate = normalize_data_path(candidate, training_data_root)
                if not normalized_candidate or normalized_candidate in seen_keys:
                    continue
                seen_keys.add(normalized_candidate)
                entries = normalized_training_examples.get(normalized_candidate, ())
                key = (None if is_random_mode else backend_id, normalized_candidate)
                position = occurrence_positions[key]
                if position < len(entries):
                    occurrence_positions[key] += 1
                    return entries[position]
            return None

        training_resolution_errors: list[str] = []
        for cond_example in conditioning_examples:
            backend_id = getattr(cond_example, "_source_dataset_id", getattr(cond_example, "data_backend_id", None))
            if backend_id is None or backend_id not in conditioning_ids:
                logger.debug(f"Skipping conditioning sample because backend {backend_id} is not registered for this batch.")
                continue

            cond_type = cond_example.get_conditioning_type()
            conditioning_types_by_backend[backend_id] = cond_type

            try:
                training_pair_path = cond_example.training_sample_path(training_dataset_id=data_backend_id)
            except Exception as exc:  # pragma: no cover - defensive guard
                training_resolution_errors.append(
                    f"{backend_id}: unable to resolve training pair for {cond_example.image_path(basename_only=False)} ({exc})"
                )
                continue

            matched = _next_training_example_for_path(training_pair_path, backend_id)
            if matched is None:
                training_resolution_errors.append(
                    f"{backend_id}: missing training metadata for {cond_example.image_path(basename_only=False)} (paired path: {training_pair_path})"
                )
                continue

            index, paired_training_example = matched
            conditioning_pairs_by_backend[backend_id].append((cond_example, training_pair_path, paired_training_example))
            conditioning_indices_by_backend[backend_id].append(index)

        if training_resolution_errors:
            preview = "; ".join(training_resolution_errors[:3])
            if len(training_resolution_errors) > 3:
                preview += "; ..."
            raise ValueError(f"Failed to resolve conditioning pairs: {preview}")

        backend_pair_counts = {backend_id: len(pairs) for backend_id, pairs in conditioning_pairs_by_backend.items()}
        debug_log(f"Counted conditioning pairs per backend: {backend_pair_counts}")

        # Separate backends by conditioning type category
        reference_backends = [
            b for b in conditioning_ids if conditioning_types_by_backend.get(b) in REFERENCE_CONDITIONING_TYPES
        ]
        mask_backends = [b for b in conditioning_ids if conditioning_types_by_backend.get(b) in MASK_CONDITIONING_TYPES]
        # Backends with None or unrecognized conditioning types are treated as untyped
        # and processed based on model requirements (backwards compatibility)
        untyped_backends = [
            b
            for b in conditioning_ids
            if conditioning_types_by_backend.get(b) not in REFERENCE_CONDITIONING_TYPES
            and conditioning_types_by_backend.get(b) not in MASK_CONDITIONING_TYPES
        ]
        debug_log(
            f"Reference backends: {reference_backends}, "
            f"Mask backends: {mask_backends}, "
            f"Untyped backends: {untyped_backends}"
        )

        # Determine the conditioning types for model input and loss masking
        # Use explicit precedence order when multiple types of same category exist
        ref_types_present = {
            cond_type for cond_type in conditioning_types_by_backend.values() if cond_type in REFERENCE_CONDITIONING_TYPES
        }
        mask_types_present = {
            cond_type for cond_type in conditioning_types_by_backend.values() if cond_type in MASK_CONDITIONING_TYPES
        }

        if len(ref_types_present) > 1:
            logger.warning(
                f"Multiple reference conditioning types in batch: {sorted(ref_types_present)}. "
                "Using first by precedence order."
            )
        if len(mask_types_present) > 1:
            logger.warning(
                f"Multiple loss-mask conditioning types in batch: {sorted(mask_types_present)}. "
                "Using first by precedence order."
            )

        # Select types by precedence (order defined in constants)
        conditioning_type = next((t for t in REFERENCE_CONDITIONING_TYPES if t in ref_types_present), None)
        loss_mask_type = next((t for t in MASK_CONDITIONING_TYPES if t in mask_types_present), None)

        assert model is not None
        has_conditioning_backends = bool(conditioning_types_by_backend) or model.requires_conditioning_dataset()
        if has_conditioning_backends:
            requires_conditioning_latents = (
                model.requires_conditioning_latents() or is_i2v_data or _flow_dpo_requires_reference_latents()
            )
            needs_reference_pixels = getattr(
                model, "requires_text_embed_conditioning_pixels", model.requires_text_embed_image_context
            )()

            # Combine reference and untyped backends for latent/pixel collection
            # Untyped backends are processed like reference backends for backwards compatibility
            latent_source_backends = reference_backends + untyped_backends

            # Collect latents from reference/untyped backends (for model input)
            if latent_source_backends and requires_conditioning_latents:
                conditioning_latents = []
                conditioning_latents_type = []
                conditioning_latents_sample_indices = []
                debug_log("Compute conditioning latents from reference/untyped backends")
                for backend_id in latent_source_backends:
                    backend_pairs = conditioning_pairs_by_backend.get(backend_id, [])
                    if not backend_pairs:
                        continue
                    _examples = [pair[0] for pair in backend_pairs]
                    _filepaths = [sample.image_path(basename_only=False) for sample in _examples]
                    reference_dataset = references[backend_id]
                    views = {getattr(sample, "dataset_read_view", None) for sample in _examples}
                    if len(views) != 1:
                        raise DatasetViewChangedError(
                            f"Conditioning dataset {backend_id} supplied multiple views in one batch."
                        )
                    (reference_view,) = views
                    backend_cond_type = conditioning_types_by_backend[backend_id]
                    if pixel_space and (backend_cond_type == "reference_strict" or grid_required):
                        _latents = conditioning_pixels(backend_pairs, dataset=dataset, model=model, view=view)
                    else:
                        _latents = compute_latents(
                            _filepaths,
                            backend_id,
                            model,
                            vae_cache=reference_dataset.vae_cache,
                            dataset=reference_dataset,
                            view=reference_view,
                            decoded_images=(
                                dict(zip(_filepaths, (sample.image for sample in _examples), strict=True))
                                if pixel_space
                                else None
                            ),
                        )
                    debug_log(
                        f"Conditioning latents computed: {len(_latents)} items with shapes: {[_latent.shape for _latent in _latents]}"
                    )

                    # unpack from dicts (vae-cache style) & shape-check
                    if isinstance(_latents[0], dict):
                        _latents = [v["latents"] for v in _latents]

                    _latents = check_latent_shapes(
                        _latents,
                        _filepaths,
                        backend_id,
                        _examples,
                        is_conditioning=(backend_cond_type == "reference_loose"),
                        vae_cache=reference_dataset.vae_cache,
                        view=reference_view,
                    )
                    conditioning_latents.append(_latents)
                    conditioning_latents_type.append(backend_cond_type)
                    conditioning_latents_sample_indices.append(conditioning_indices_by_backend[backend_id])

            # Preserve the existing group order while recording exact text context per occurrence.
            if latent_source_backends and needs_reference_pixels:
                conditioning_pixel_values = []
                debug_log("Collect conditioning pixel values from reference/untyped backends for text embed image context")
                for backend_id in latent_source_backends:
                    backend_pairs = conditioning_pairs_by_backend.get(backend_id, [])
                    if not backend_pairs:
                        continue
                    _pixel_values = conditioning_pixels(backend_pairs, dataset=dataset, model=model, view=view)
                    debug_log(f"Found {len(_pixel_values)} reference pixel values for image context.")
                    conditioning_pixel_values.append(
                        torch.stack([pixels.to(StateTracker.get_accelerator().device) for pixels in _pixel_values])
                    )
                    for (_, _, paired), pixels in zip(backend_pairs, conditioning_pixel_values[-1], strict=True):
                        reference_pixels.setdefault(id(paired), pixels)

            # Collect pixels from mask backends (for loss masking)
            if mask_backends:
                if conditioning_pixel_values is None:
                    conditioning_pixel_values = []
                debug_log("Collect conditioning pixel values from mask backends for loss masking")
                for backend_id in mask_backends:
                    backend_pairs = conditioning_pairs_by_backend.get(backend_id, [])
                    if not backend_pairs:
                        continue
                    _pixel_values = conditioning_pixels(backend_pairs, dataset=dataset, model=model, view=view)
                    debug_log(f"Found {len(_pixel_values)} mask pixel values.")
                    conditioning_pixel_values.append(
                        torch.stack([pixels.to(StateTracker.get_accelerator().device) for pixels in _pixel_values])
                    )

            if controlnet_enabled and not requires_conditioning_latents:
                pairs_by_example = {id(pair[2]): pair for pairs in conditioning_pairs_by_backend.values() for pair in pairs}
                if len(pairs_by_example) != len(examples):
                    raise ValueError("Each training sample must have a paired ControlNet image.")
                controlnet_pixels = conditioning_pixels(
                    [pairs_by_example[id(example)] for example in examples], dataset=dataset, model=model, view=view
                ).to(StateTracker.get_accelerator().device)
                conditioning_pixel_values = [controlnet_pixels, *(conditioning_pixel_values or [])]

    def _conditioning_pixel_value_for_example(example):
        pixel_tensor = reference_pixels.get(id(example))
        if pixel_tensor is None:
            return None
        if pixel_tensor.dim() == 4 and pixel_tensor.size(0) == 1:
            pixel_tensor = pixel_tensor.squeeze(0)
        if pixel_tensor.dim() != 3:
            return None
        pixel_tensor = pixel_tensor.to(torch.float32)
        tensor_max = pixel_tensor.max().item()
        tensor_min = pixel_tensor.min().item()
        if tensor_max > 1.0 or tensor_min < 0.0:
            # Most datasets store conditioning pixels in [-1, 1]
            if tensor_max <= 1.0 and tensor_min >= -1.0:
                pixel_tensor = (pixel_tensor + 1.0) / 2.0
            else:
                pixel_tensor = pixel_tensor / 255.0
        pixel_tensor = pixel_tensor.clamp(0.0, 1.0)
        return pixel_tensor.detach().to("cpu")

    # Compute embeddings and handle dropped conditionings
    debug_log(f"Extract captions. {is_combined_mode=}, {is_random_mode=}, {has_conditioning_captions=}")

    if has_conditioning_captions and is_random_mode:
        paired_captions = {
            id(example): sample.caption for pairs in conditioning_pairs_by_backend.values() for sample, _, example in pairs
        }
        captions = [
            (paired_captions.get(id(example)) if not example["drop_conditioning"] else None)
            or example["instance_prompt_text"]
            for example in examples
        ]
        debug_log(f"Pull cached text embeds. conditioning captions: {captions}")
    else:
        # Use training captions (default behavior)
        captions = [example["instance_prompt_text"] for example in examples]
        debug_log(f"Pull cached text embeds. Using training set captions: {captions}")
    prompt_requests = []
    unconditional_prompt_requests = []
    load_unconditional_embeddings = "unconditional_text_embeddings" in _distillation_training_batch_requirements()
    key_type = TextEmbedCacheKey.CAPTION
    getter = getattr(model, "text_embed_cache_key", None)
    if callable(getter):
        try:
            key_type = getter()
        except Exception as exc:
            debug_log(f"text_embed_cache_key() lookup failed on model {type(model)}: {exc}")

    if uses_text_embeddings_cache:
        dataset_bindings = {**references, dataset.id: dataset} if model.requires_text_embed_image_context() else None
        for idx, caption in enumerate(captions):
            example = examples[idx]
            example_path = example.get("image_path")
            example_backend_id = example.get("data_backend_id")
            normalized_identifier = normalize_data_path(example_path, training_data_root)
            metadata_builder = getattr(model, "text_embed_cache_metadata_for_sample", None)

            def _build_prompt_metadata(prompt):
                prompt_metadata = {
                    "image_path": example_path,
                    "data_backend_id": example_backend_id,
                    "prompt": prompt,
                    "dataset_relative_path": normalized_identifier,
                }
                if dataset_bindings is not None:
                    prompt_metadata["dataset_bindings"] = dataset_bindings
                if conditioning_examples:
                    reference_paths, reference_backend_ids = [], []
                    for backend_id in reference_backends + untyped_backends:
                        pairs = conditioning_pairs_by_backend[backend_id]
                        for sample, _, paired_example in pairs:
                            if paired_example is example:
                                reference_paths.append(sample.image_path(basename_only=False))
                                reference_backend_ids.append(backend_id)
                    if reference_paths:
                        prompt_metadata["image_paths"] = reference_paths
                        prompt_metadata["data_backend_ids"] = reference_backend_ids
                if callable(metadata_builder):
                    prompt_metadata.update(
                        metadata_builder(
                            example=example,
                            latent=None if overlap_pixels else latent_batch[idx],
                            prompt=prompt,
                            data_backend_id=example_backend_id,
                            dataset_relative_path=normalized_identifier,
                        )
                    )
                return prompt_metadata

            metadata = _build_prompt_metadata(caption)
            # Only include conditioning pixels for text embedding when using a single
            # conditioning image. With multiple backends in combined mode, skip image
            # context in embeddings and rely solely on latent references.
            # (In random mode with multiple backends, only one image is selected, so
            # we can still use it for text embedding context.)
            has_multiple_combined_refs = len(conditioning_ids) > 1 and is_combined_mode
            pixel_value = None
            if (
                not has_multiple_combined_refs
                and getattr(model, "requires_text_embed_conditioning_pixels", model.requires_text_embed_image_context)()
            ):
                pixel_value = _conditioning_pixel_value_for_example(example)
                if pixel_value is not None:
                    metadata["conditioning_pixel_values"] = pixel_value
                    metadata["conditioning_pixel_values_range"] = (0.0, 1.0)
            prompt_requests.append(
                text_embed_request(
                    model, key_type, caption, metadata, example_backend_id, example_path, normalized_identifier
                )
            )
            if load_unconditional_embeddings:
                unconditional_metadata = _build_prompt_metadata("")
                if pixel_value is not None:
                    unconditional_metadata.update(
                        conditioning_pixel_values=pixel_value, conditioning_pixel_values_range=(0.0, 1.0)
                    )
                unconditional_prompt_requests.append(
                    text_embed_request(
                        model, key_type, "", unconditional_metadata, example_backend_id, example_path, normalized_identifier
                    )
                )

    if text_embed_cache is not None and not text_embed_cache.disabled:
        # Keep the encoders on the collation thread and its active accelerator stream.
        with (
            prefetch_encoding_context(),
            concurrent.futures.ThreadPoolExecutor(max_workers=1) if overlap_pixels else nullcontext() as worker,
        ):
            pixels = worker.submit(copy_context().run, prepare_latents) if worker is not None else None
            all_text_encoder_outputs = compute_prompt_embeddings(prompt_requests, text_embed_cache, model)
            unconditional_text_encoder_outputs = (
                compute_prompt_embeddings(unconditional_prompt_requests, text_embed_cache, model)
                if unconditional_prompt_requests
                else {}
            )
            if pixels is not None:
                latent_batch = pixels.result()
    else:
        all_text_encoder_outputs = {}
        unconditional_text_encoder_outputs = {}
    # TODO: Remove model-specific logic from collate.
    if StateTracker.get_model_family() in ["sdxl", "kolors"]:
        debug_log("Compute and stack SDXL time ids")
        all_text_encoder_outputs["batch_time_ids"] = gather_conditional_sdxl_size_features(
            examples, latent_batch, StateTracker.get_weight_dtype()
        )
        debug_log(
            f"Time ids stacked to {all_text_encoder_outputs['batch_time_ids'].shape}: {all_text_encoder_outputs['batch_time_ids']}"
        )
    elif StateTracker.get_model_family() == "pixart_sigma":
        debug_log("Compute and stack PixArt time ids")
        all_text_encoder_outputs["batch_time_ids"] = gather_conditional_pixart_size_features(
            examples, latent_batch, StateTracker.get_weight_dtype()
        )

    # Extract S2V audio paths for speech-to-video models
    s2v_audio_paths = []
    s2v_audio_backend_ids = []
    for example in examples:
        audio_path = None
        audio_backend_id = None
        if isinstance(example, dict):
            audio_path = example.get("s2v_audio_path")
            audio_backend_id = example.get("s2v_audio_backend_id")
        elif hasattr(example, "image_metadata") and example.image_metadata:
            audio_path = example.image_metadata.get("s2v_audio_path")
            audio_backend_id = example.image_metadata.get("s2v_audio_backend_id")
        elif hasattr(example, "_s2v_audio_path"):
            audio_path = example._s2v_audio_path
            audio_backend_id = getattr(example, "_s2v_audio_backend_id", None)
        s2v_audio_paths.append(audio_path)
        s2v_audio_backend_ids.append(audio_backend_id)

    linked_audio = {audio.id: audio for audio in dataset.audio_datasets} if dataset_type == "video" else {}
    if linked_audio:
        for index, path in enumerate(filepaths):
            example = examples[index]
            if s2v_audio_paths[index] is not None or (isinstance(example, dict) and "s2v_audio_path" in example):
                continue
            pair = dataset.resolve_s2v_audio(path)
            if pair is not None:
                audio_dataset, audio_ref = pair
                s2v_audio_paths[index] = audio_ref
                s2v_audio_backend_ids[index] = audio_dataset.id
        if len(linked_audio) == 1:
            default_id = next(iter(linked_audio))
            s2v_audio_backend_ids = [
                (backend_id or default_id) if path is not None else backend_id
                for path, backend_id in zip(s2v_audio_paths, s2v_audio_backend_ids, strict=True)
            ]

    audio_latent_batch = None
    audio_latent_mask = None
    uses_audio_latents = False
    if model is not None:
        try:
            uses_audio_latents = bool(model.uses_audio_latents_for_data_backend(batch_backend_id))
        except AttributeError:
            uses_audio_latents = False
    if uses_audio_latents and any(s2v_audio_paths):
        if dataset_type == "video":
            grouped: dict[str, list[int]] = {}
            for idx, path in enumerate(s2v_audio_paths):
                if path is None:
                    continue
                backend_id = s2v_audio_backend_ids[idx]
                if backend_id not in linked_audio:
                    raise ValueError(
                        f"Audio dataset {backend_id!r} for {path} is not linked to {dataset.id} via s2v_datasets."
                    )
                grouped.setdefault(backend_id, []).append(idx)

            audio_latents_by_index: list[torch.Tensor | None] = [None] * len(s2v_audio_paths)
            for backend_id, indices in grouped.items():
                audio_paths = [s2v_audio_paths[i] for i in indices]
                audio = linked_audio[backend_id]
                latents = compute_latents(
                    audio_paths,
                    backend_id,
                    model,
                    vae_cache=audio.vae_cache,
                    dataset=audio,
                    view=audio.published_read_view(),
                )
                for offset, latent in zip(indices, latents, strict=True):
                    if isinstance(latent, dict):
                        latent = latent.get("latents")
                    audio_latents_by_index[offset] = latent

            first_latent = next((latent for latent in audio_latents_by_index if torch.is_tensor(latent)), None)
            if first_latent is not None:
                filled = []
                for latent in audio_latents_by_index:
                    if latent is None:
                        filled.append(torch.zeros_like(first_latent))
                    else:
                        if latent.shape != first_latent.shape:
                            raise ValueError(
                                f"S2V audio latent shape mismatch. Expected {first_latent.shape} but got {latent.shape}."
                            )
                        filled.append(latent)
                audio_latent_batch = torch.stack(filled, dim=0)
                audio_latent_mask = torch.tensor(
                    [1 if path is not None else 0 for path in s2v_audio_paths], dtype=torch.float32
                )

    # Handle audio-only mode: transfer audio latents and set video mask
    video_latent_mask = None
    if is_audio_only:
        # For audio-only datasets, the latent_batch contains audio latents from the audio VAE cache
        # We need to move them to audio_latent_batch and set video latents to None
        if audio_latent_batch is None and latent_batch is not None:
            # The latent_batch contains audio latents - move them
            if isinstance(latent_batch, list):
                audio_latent_batch = torch.stack(latent_batch, dim=0) if len(latent_batch) > 0 else None
            else:
                audio_latent_batch = latent_batch
            audio_latent_mask = torch.ones(len(examples), dtype=torch.float32)
            latent_batch = None  # Signal that video latents need to be built by the model

        # Set video latent mask to zeros (mask out video loss)
        batch_size = len(examples)
        video_latent_mask = torch.zeros(batch_size, dtype=torch.float32)

    # Grounding annotations
    grounding_batch = None
    max_grounding_entities = getattr(StateTracker.get_args(), "max_grounding_entities", None)
    if max_grounding_entities and max_grounding_entities > 0:
        if text_embed_cache is None:
            raise ValueError("Grounding annotations require a text embedding cache.")
        from simpletuner.helpers.training.grounding.collate import GroundingCollate

        grounding_collate = GroundingCollate(
            max_entities=max_grounding_entities,
            vae_scale_factor=model.vae_output_scaling_factor if hasattr(model, "vae_output_scaling_factor") else 8,
        )
        # Detect video batches: latent_batch has 5 dims (B, C, T, H, W)
        grounding_num_frames = 1
        if latent_batch is not None and latent_batch.dim() == 5:
            grounding_num_frames = latent_batch.shape[2]
        grounding_batch = grounding_collate.build_batch(
            examples=examples,
            dataset_root=dataset.instance_data_dir,
            text_embed_cache=text_embed_cache,
            grounding_image_cache=dataset.grounding_image_embed_cache,
            num_frames=grounding_num_frames,
        )

    grid = {}
    if grid_required:
        sizes = [(record.get("json_metadata") or {}).get("pixel_size") for record in examples]
        if any(type(size) is not int or size < 1 for size in sizes):
            raise ValueError("Expected a positive integer pixel_size for every image in the batch.")
        grid["pixel_size"] = torch.tensor(sizes, dtype=torch.long)
    return {
        **grid,
        **({"dataset_continuation": continuation} if continuation is not None else {}),
        "latent_batch": latent_batch,
        "latent_metadata": latent_metadata,
        "filepaths": filepaths,
        "data_backend_id": batch_backend_id,
        "prompts": captions,
        "text_conditioning_mask": torch.tensor([bool(caption) for caption in captions], dtype=torch.bool),
        "text_encoder_output": all_text_encoder_outputs,
        **({"negative_text_encoder_output": unconditional_text_encoder_outputs} if load_unconditional_embeddings else {}),
        "prompt_embeds": all_text_encoder_outputs.get("prompt_embeds"),
        "negative_prompt_embeds": unconditional_text_encoder_outputs.get("prompt_embeds"),
        "negative_text_token_tags": unconditional_text_encoder_outputs.get("text_token_tags"),
        "negative_encoder_attention_mask": unconditional_text_encoder_outputs.get("attention_masks"),
        "negative_add_text_embeds": unconditional_text_encoder_outputs.get("pooled_prompt_embeds"),
        "add_text_embeds": all_text_encoder_outputs.get("pooled_prompt_embeds"),
        "t5xxl_ids": all_text_encoder_outputs.get("t5xxl_ids"),
        "t5xxl_weights": all_text_encoder_outputs.get("t5xxl_weights"),
        "batch_time_ids": all_text_encoder_outputs.get("batch_time_ids"),
        "conditioning_pixel_values": conditioning_pixel_values,
        "conditioning_latents": conditioning_latents,
        "conditioning_latents_type": conditioning_latents_type,
        "conditioning_latents_sample_indices": conditioning_latents_sample_indices,
        "conditioning_image_embeds": conditioning_image_embeds,
        "conditioning_captions": conditioning_captions,
        "encoder_attention_mask": all_text_encoder_outputs.get("attention_masks"),
        "is_regularisation_data": is_regularisation_data,
        "is_i2v_data": is_i2v_data,
        "conditioning_type": conditioning_type,
        "loss_mask_type": loss_mask_type,
        "audio_latent_batch": audio_latent_batch,
        "audio_latent_mask": audio_latent_mask,
        "video_latent_mask": video_latent_mask,
        "is_audio_only": is_audio_only,
        "s2v_audio_paths": s2v_audio_paths if any(s2v_audio_paths) else None,
        "s2v_audio_backend_ids": s2v_audio_backend_ids if any(s2v_audio_backend_ids) else None,
        "grounding_batch": grounding_batch,
        "slider_strength": batch.get("slider_strength"),
    }
