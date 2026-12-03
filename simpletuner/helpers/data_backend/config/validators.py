"""Shared validation functions for backend configurations."""

import os
from typing import Any, Dict, List, Optional, Union

from simpletuner.helpers.data_backend.dataset_types import DatasetType, ensure_dataset_type
from simpletuner.helpers.training.state_tracker import StateTracker


def validate_crop_aspect(
    crop_aspect: str,
    crop_aspect_buckets: Optional[List[Union[float, Dict[str, Any]]]] = None,
    backend_id: str = "",
) -> None:
    valid_crop_aspects = ["square", "preserve", "random", "closest"]
    if crop_aspect not in valid_crop_aspects:
        raise ValueError(f"(id={backend_id}) crop_aspect must be one of {valid_crop_aspects}.")


def validate_crop_aspect_buckets(
    crop_aspect: str, crop_aspect_buckets: Optional[List[Union[float, Dict[str, Any]]]], backend_id: str
) -> None:
    if crop_aspect in ["random", "closest"]:
        if not crop_aspect_buckets or not isinstance(crop_aspect_buckets, list):
            raise ValueError(
                f"(id={backend_id}) crop_aspect_buckets must be provided when crop_aspect is set to 'random'."
                " This should be a list of float values or a list of dictionaries following the format: {{'aspect_bucket': float, 'weight': float}}."
                " The weight represents how likely this bucket is to be chosen, and all weights should add up to 1.0 collectively."
            )

        for bucket in crop_aspect_buckets:
            if type(bucket) not in [float, int, dict]:
                raise ValueError(
                    f"(id={backend_id}) crop_aspect_buckets must be a list of float values or a list of dictionaries following the format: {{'aspect_bucket': float, 'weight': float}}."
                    " The weight represents how likely this bucket is to be chosen, and all weights should add up to 1.0 collectively."
                )


def validate_crop_style(crop_style: str, backend_id: str = "") -> None:
    valid_crop_styles = ["random", "corner", "center", "centre", "face"]
    if crop_style not in valid_crop_styles:
        raise ValueError(f"(id={backend_id}) crop_style must be one of {valid_crop_styles}.")


def validate_dataset_type(dataset_type: str, valid_types: List[str], backend_id: str) -> None:
    normalized_type = ensure_dataset_type(dataset_type)
    normalized_valid = [ensure_dataset_type(value) for value in valid_types]
    if normalized_type not in normalized_valid:
        raise ValueError(f"(id={backend_id}) dataset_type must be one of {[value.value for value in normalized_valid]}.")


def validate_resolution_type(resolution_type: str, backend_id: str) -> None:
    valid_resolution_types = ["pixel", "area", "pixel_area"]
    if resolution_type not in valid_resolution_types:
        raise ValueError(f"(id={backend_id}) resolution_type must be one of {valid_resolution_types}.")


def validate_image_size_constraints(
    maximum_image_size: Optional[Union[int, float]],
    target_downsample_size: Optional[Union[int, float]],
    resolution_type: str,
    model_family: str,
    backend_id: str,
) -> None:
    if maximum_image_size and not target_downsample_size:
        raise ValueError(
            "When a data backend is configured to use `maximum_image_size`, you must also provide a value for `target_downsample_size`."
        )

    # Validate maximum_image_size
    if maximum_image_size:
        if (
            resolution_type == "area"
            and maximum_image_size >= 20
            and not os.environ.get("SIMPLETUNER_MAXIMUM_IMAGE_SIZE_OVERRIDE", False)
        ):
            raise ValueError(
                f"(id={backend_id}) maximum_image_size must be less than 20 megapixels when resolution_type is 'area'."
            )
        elif resolution_type == "pixel" and maximum_image_size < 512 and model_family != "deepfloyd":
            raise ValueError(
                f"(id={backend_id}) maximum_image_size must be at least 512 pixels when resolution_type is 'pixel'."
            )

    # Validate target_downsample_size
    if target_downsample_size:
        if (
            resolution_type == "area"
            and target_downsample_size >= 20
            and not os.environ.get("SIMPLETUNER_MAXIMUM_IMAGE_SIZE_OVERRIDE", False)
        ):
            raise ValueError(
                f"(id={backend_id}) target_downsample_size must be less than 20 megapixels when resolution_type is 'area'."
            )
        elif resolution_type == "pixel" and target_downsample_size < 512 and model_family != "deepfloyd":
            raise ValueError(
                f"(id={backend_id}) target_downsample_size must be at least 512 pixels when resolution_type is 'pixel'."
            )


def validate_resolution_constraints(*args, **kwargs) -> None:
    # backward-compatible alias

    validate_image_size_constraints(*args, **kwargs)


def validate_caption_strategy_compatibility(
    caption_strategy: str, metadata_backend: str, backend_type: str, backend_id: str
) -> None:
    # Check parquet + json/discovery incompatibility
    if caption_strategy == "parquet" and metadata_backend in ["json", "discovery"]:
        raise ValueError(
            f"(id={backend_id}) Cannot use caption_strategy=parquet with metadata_backend={metadata_backend}. Instead, it is recommended to use the textfile strategy and extract your captions into txt files."
        )

    # Check huggingface caption strategy compatibility
    if caption_strategy == "huggingface" and backend_type != "huggingface":
        raise ValueError(
            f"(id={backend_id}) caption_strategy='huggingface' can only be used with type='huggingface' backends"
        )

    if caption_strategy == "webshart" and backend_type != "webshart":
        raise ValueError(f"(id={backend_id}) caption_strategy='webshart' can only be used with type='webshart' backends")


def validate_huggingface_backend_settings(
    backend_type: str, metadata_backend: Optional[str], caption_strategy: Optional[str], backend_id: str
) -> Dict[str, str]:
    if backend_type != "huggingface":
        return {"metadata_backend": metadata_backend, "caption_strategy": caption_strategy}

    # Validate metadata_backend for huggingface
    if metadata_backend is not None and metadata_backend != "huggingface":
        raise ValueError(
            f"(id={backend_id}) When using a huggingface data backend, metadata_backend must be set to 'huggingface'."
        )

    # Validate caption_strategy for huggingface
    if caption_strategy is not None and caption_strategy not in ["huggingface", "instanceprompt"]:
        raise ValueError(
            f"(id={backend_id}) When using a huggingface data backend, caption_strategy must be set to 'huggingface'."
        )

    # Set defaults
    return {"metadata_backend": metadata_backend or "huggingface", "caption_strategy": caption_strategy or "huggingface"}


def validate_webshart_sampling_policy(webshart) -> None:
    if webshart is None:
        return
    if not isinstance(webshart, dict):
        raise ValueError("webshart must be an object containing the dataset settings.")
    if webshart.get("sampling_policy") not in (None, "", "global", "shard_local", "rank_shard_local"):
        raise ValueError("webshart.sampling_policy must be global, shard_local or rank_shard_local.")


def validate_webshart_window_shards(webshart) -> None:
    if not isinstance(webshart, dict) or webshart.get("window_shards") is None:
        return
    width = webshart["window_shards"]
    if type(width) is not int or not 1 <= width <= 2**53 - 1:
        raise ValueError("webshart.window_shards must be a positive, JSON-safe integer.")
    policy = webshart.get("sampling_policy")
    if policy not in ("shard_local", "rank_shard_local"):
        raise ValueError("webshart.window_shards requires shard-local sampling.")
    if width != 1 and (policy == "rank_shard_local" or webshart.get("shuffle_seed") is not None):
        raise ValueError("Rank-owned or explicitly seeded shard sampling requires webshart.window_shards=1.")


def validate_webshart_sampling_order(webshart) -> None:
    if not isinstance(webshart, dict) or webshart.get("sampling_order") is None:
        return
    if webshart["sampling_order"] not in ("sequential", "shuffled"):
        raise ValueError("webshart.sampling_order must be sequential or shuffled.")
    if webshart.get("sampling_policy") not in ("shard_local", "rank_shard_local"):
        raise ValueError("webshart.sampling_order requires shard-local sampling.")


def validate_webshart_shuffle_seed(webshart) -> None:
    if not isinstance(webshart, dict) or webshart.get("shuffle_seed") is None:
        return
    seed = webshart["shuffle_seed"]
    if type(seed) is not int or not 0 <= seed <= 2**53 - 1:
        raise ValueError("webshart.shuffle_seed must be an integer between 0 and 9007199254740991.")
    if webshart.get("sampling_policy") not in ("shard_local", "rank_shard_local"):
        raise ValueError("webshart.shuffle_seed requires shard-local sampling.")


def validate_webshart_caption_key(caption_key) -> None:
    if caption_key is None:
        return
    keys = [caption_key] if isinstance(caption_key, str) else caption_key
    if not isinstance(keys, list) or not keys or any(not isinstance(key, str) or not key.strip() for key in keys):
        raise ValueError("webshart.caption_key must be a non-empty string or a non-empty list of non-empty strings.")


def validate_webshart_backend_settings(
    backend_type: str, metadata_backend: Optional[str], caption_strategy: Optional[str], backend_id: str
) -> Dict[str, str]:
    if backend_type != "webshart":
        return {"metadata_backend": metadata_backend, "caption_strategy": caption_strategy}

    if metadata_backend is not None and metadata_backend != "webshart":
        raise ValueError(
            f"(id={backend_id}) When using a webshart data backend, metadata_backend must be set to 'webshart'."
        )

    if caption_strategy is not None and caption_strategy not in ["webshart", "instanceprompt"]:
        raise ValueError(
            f"(id={backend_id}) When using a webshart data backend, caption_strategy must be set to 'webshart' or 'instanceprompt'."
        )

    return {"metadata_backend": metadata_backend or "webshart", "caption_strategy": caption_strategy or "webshart"}


def validate_video_frame_settings(min_frames: int, num_frames: int, backend_id: str) -> None:
    # Check if both are integers
    if not all([isinstance(min_frames, int), isinstance(num_frames, int)]):
        raise ValueError(
            f"video->min_frames and video->num_frames must be integers. Received min_frames={min_frames} and num_frames={num_frames}."
        )

    # Check if both are positive
    if min_frames < 1 or num_frames < 1:
        raise ValueError(
            f"video->min_frames and video->num_frames must be greater than 0. Received min_frames={min_frames} and num_frames={num_frames}."
        )

    # Check relationship between min and target frames
    if min_frames < num_frames:
        raise ValueError(
            f"video->min_frames must be greater than or equal to video->num_frames. Received min_frames={min_frames} and num_frames={num_frames}."
        )


def validate_backend_id(backend_id: str) -> None:
    if not backend_id or backend_id == "":
        raise ValueError("Backend configuration must have a non-empty 'id' field.")


def check_for_caption_filter_list_misuse(
    dataset_type: Union[str, DatasetType], has_caption_filter_list: bool, backend_id: str
) -> None:
    normalized = ensure_dataset_type(dataset_type, default=DatasetType.IMAGE)
    if has_caption_filter_list and normalized is not DatasetType.TEXT_EMBEDS:
        raise ValueError(
            f"caption_filter_list is only a valid setting for text datasets. It is currently set for the {normalized.value} dataset {backend_id}."
        )


def validate_caption_data_generator(value: dict) -> dict:
    """Validate the captions-only image generation recipe."""
    import math

    if not isinstance(value, dict):
        raise ValueError("data_generator must be an object.")
    allowed = {"batch_size", "resolutions", "num_inference_steps", "guidance_scale", "seed", "output_dir"}
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"Unknown data_generator fields: {', '.join(sorted(unknown))}")
    result = {"batch_size": 1, "num_inference_steps": 40, "guidance_scale": 1.0, "seed": 0, **value}
    for name in ("batch_size", "num_inference_steps"):
        if type(result[name]) is not int or result[name] < 1:
            raise ValueError(f"data_generator.{name} must be a positive integer.")
    if type(result["seed"]) is not int or not 0 <= result["seed"] < 2**63:
        raise ValueError("data_generator.seed must be an integer between 0 and 2**63 - 1.")
    guidance = result["guidance_scale"]
    if isinstance(guidance, bool) or not isinstance(guidance, (int, float)) or not math.isfinite(guidance) or guidance < 0:
        raise ValueError("data_generator.guidance_scale must be a finite non-negative number.")
    if "output_dir" in result and (not isinstance(result["output_dir"], str) or not result["output_dir"].strip()):
        raise ValueError("data_generator.output_dir must be a non-empty path.")
    resolutions = result.get("resolutions")
    if not isinstance(resolutions, list) or not resolutions:
        raise ValueError("data_generator.resolutions must be a non-empty list such as ['1024x1024', '768x1024'].")
    normalized = []
    for resolution in resolutions:
        parts = resolution.split("x") if isinstance(resolution, str) else []
        if len(parts) != 2 or any(not part.isascii() or not part.isdecimal() for part in parts):
            raise ValueError("data_generator.resolutions entries must use WIDTHxHEIGHT pixel dimensions.")
        width, height = map(int, parts)
        if min(width, height) < 32 or width % 32 or height % 32:
            raise ValueError("data_generator.resolutions dimensions must be positive multiples of 32.")
        canonical = f"{width}x{height}"
        if canonical in normalized:
            raise ValueError("data_generator.resolutions must not contain duplicate buckets.")
        normalized.append(canonical)
    result["resolutions"] = normalized
    return result
