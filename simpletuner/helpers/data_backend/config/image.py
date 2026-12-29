"""Image backend configuration class."""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from simpletuner.helpers.data_backend.dataset_types import DatasetType, parse_positive_train_batch_size
from simpletuner.helpers.training.state_tracker import StateTracker

from . import validators
from .base import BaseBackendConfig

logger = logging.getLogger("ImageBackendConfig")


WEBSHART_CACHE_KEYS = (
    "cache_dir",
    "metadata_cache_dir",
    "shard_cache_dir",
    "shard_cache_gb",
    "repacked_cache_gb",
    "transform_cache_gb",
    "parallel_downloads",
    "buffer_size",
)


def dataset_pixel_size(backend: dict, dataset_type: DatasetType) -> Optional[int]:
    size = backend.get("pixel_size")
    if size is not None:
        if dataset_type != DatasetType.IMAGE:
            raise ValueError("pixel_size requires an image dataset.")
        if type(size) is not int or size < 1:
            raise ValueError("pixel_size must be a positive integer.")
    return size


def local_instance_data_dir(backend: dict) -> str:
    root = str(backend.get("instance_data_dir") or "").strip()
    return (root.rstrip("/") or "/") if root else ""


@dataclass
class ImageBackendConfig(BaseBackendConfig):

    instance_data_dir: Union[str, List[str]] = ""
    aws_data_prefix: Union[str, List[str]] = ""

    crop: bool = False
    pixel_size: Optional[int] = None
    align_pixel_grid: bool = False
    exclude_uniform_images: bool = False
    crop_aspect: str = "square"
    crop_aspect_buckets: Optional[List[Union[float, Dict[str, Any]]]] = None
    crop_style: str = "random"

    csv_cache_dir: Optional[str] = None
    csv_file: Optional[str] = None
    csv_caption_column: Optional[str] = None
    csv_url_column: Optional[str] = None

    aws_bucket_name: Optional[str] = None
    aws_region_name: Optional[str] = None
    aws_endpoint_url: Optional[str] = None
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None
    aws_session_token: Optional[str] = None
    aws_max_pool_connections: Optional[int] = None

    dataset_name: Optional[str] = None
    dataset_config: Optional[str] = None
    data_files: Optional[Any] = None
    split: Optional[str] = "train"
    revision: Optional[str] = None
    image_column: Optional[str] = "image"
    video_column: Optional[str] = "video"
    audio_column: Optional[str] = "audio"
    huggingface_cache_dir: Optional[str] = None
    huggingface_streaming: Optional[bool] = None
    huggingface_num_proc: Optional[int] = None
    huggingface_composite_config: Optional[Dict[str, Any]] = None
    has_huggingface_block: bool = False
    huggingface_auto_load: Optional[bool] = None

    webshart: Optional[Dict[str, Any]] = None
    webshart_source: Optional[str] = None
    webshart_metadata: Optional[str] = None
    webshart_hf_token: Optional[str] = None
    webshart_subfolder: Optional[str] = None
    webshart_cache_dir: Optional[str] = None
    webshart_shard_cache_gb: Optional[float] = None
    webshart_parallel_downloads: Optional[int] = None
    webshart_buffer_size: Optional[int] = None
    webshart_max_file_size: Optional[int] = None
    webshart_optimize_captions: Optional[bool] = None
    webshart_caption_key: Optional[Union[str, List[str]]] = None

    vae_cache_clear_each_epoch: Optional[bool] = None
    delete_problematic_images: Optional[bool] = None
    probability: float = 1.0
    timestep_sampling_offset: float = 0.0
    repeats: int = 0
    disable_validation: bool = False
    hash_filenames: Optional[bool] = None
    shorten_filenames: Optional[bool] = None
    source_dataset_id: Optional[str] = None

    minimum_image_size: Optional[Union[int, float]] = None
    minimum_aspect_ratio: Optional[Union[int, float]] = None
    maximum_aspect_ratio: Optional[Union[int, float]] = None
    max_num_samples: Optional[int] = None

    conditioning: Optional[Dict[str, Any]] = None
    conditioning_config: Optional[Dict[str, Any]] = None
    conditioning_data: Optional[str] = None
    conditioning_type: Optional[str] = None

    parquet: Optional[Dict[str, Any]] = None
    data_generator: Optional[Dict[str, Any]] = None
    caption_file_extensions: Optional[List[str]] = None

    video: Optional[Dict[str, Any]] = None

    vae_cache_ondemand: bool = False
    vae_cache_disable: bool = False

    is_regularisation_data: bool = False
    is_regularization_data: bool = False
    train_batch_size: Optional[int] = None

    @classmethod
    def from_dict(cls, backend_dict: Dict[str, Any], args: Dict[str, Any]) -> "ImageBackendConfig":
        if "disable_vae_cache" in backend_dict:
            raise ValueError(
                f"(id={backend_dict.get('id')}) disable_vae_cache has been removed. Use vae_cache_disable instead."
            )

        def _get_arg(key: str, default: Any = None) -> Any:
            if isinstance(args, dict):
                return args.get(key, default)
            return getattr(args, key, default)

        vae_cache_disable = bool(backend_dict.get("vae_cache_disable", False))
        vae_cache_ondemand = bool(backend_dict.get("vae_cache_ondemand", False)) or vae_cache_disable
        config = cls(
            id=backend_dict["id"],
            backend_type=backend_dict.get("type", "local"),
            dataset_type=DatasetType.from_value(backend_dict.get("dataset_type"), DatasetType.IMAGE),
            vae_cache_ondemand=vae_cache_ondemand,
            vae_cache_disable=vae_cache_disable,
        )

        config.disabled = backend_dict.get("disabled", backend_dict.get("disable", False))

        if config.backend_type == "local":
            config.instance_data_dir = local_instance_data_dir(backend_dict)
        else:
            config.instance_data_dir = backend_dict.get("instance_data_dir", backend_dict.get("aws_data_prefix", ""))
        config.aws_data_prefix = backend_dict.get("aws_data_prefix", "")

        config.crop = backend_dict.get("crop", False)
        config.pixel_size = dataset_pixel_size(backend_dict, config.dataset_type)
        for flag in ("align_pixel_grid", "exclude_uniform_images"):
            value = backend_dict.get(flag, False)
            if not isinstance(value, bool):
                raise ValueError(f"{flag} must be a boolean.")
            setattr(config, flag, value)
        config.crop_aspect = backend_dict.get("crop_aspect", "square")
        config.crop_aspect_buckets = backend_dict.get("crop_aspect_buckets")
        config.crop_style = backend_dict.get("crop_style", "random")

        config.metadata_backend = backend_dict.get("metadata_backend")
        if (config.align_pixel_grid or config.exclude_uniform_images) and config.dataset_type != DatasetType.IMAGE:
            raise ValueError("Pixel grid alignment and uniform filtering require an image dataset.")
        if config.exclude_uniform_images:
            if config.backend_type == "webshart":
                if not (backend_dict.get("webshart") or {}).get("sampling_policy"):
                    raise ValueError("exclude_uniform_images requires a native webshart.sampling_policy.")
            elif config.backend_type == "huggingface" or config.metadata_backend not in (None, "", "discovery", "json"):
                raise ValueError("exclude_uniform_images requires discovery metadata or native Webshart sampling.")
        config.caption_strategy = backend_dict.get("caption_strategy")
        for key in (
            "cache_file_suffix",
            "only_instance_prompt",
            "instance_prompt",
            "prepend_instance_prompt",
            "disable_multiline_split",
        ):
            if key in backend_dict:
                config.config[key] = backend_dict[key]

        config.minimum_image_size = backend_dict.get("minimum_image_size", _get_arg("minimum_image_size"))
        config.maximum_image_size = backend_dict.get("maximum_image_size", _get_arg("maximum_image_size"))
        config.target_downsample_size = backend_dict.get("target_downsample_size", _get_arg("target_downsample_size"))
        config.max_num_samples = backend_dict.get("max_num_samples")
        config.minimum_aspect_ratio = backend_dict.get("minimum_aspect_ratio")
        config.maximum_aspect_ratio = backend_dict.get("maximum_aspect_ratio")

        config.resolution = backend_dict.get("resolution", _get_arg("resolution"))
        config.resolution_type = backend_dict.get("resolution_type", _get_arg("resolution_type"))

        # CSV specific settings
        if config.backend_type == "csv":
            config.csv_cache_dir = backend_dict.get("csv_cache_dir")
            config.csv_file = backend_dict.get("csv_file")
            config.csv_caption_column = backend_dict.get("csv_caption_column")
            config.csv_url_column = backend_dict.get("csv_url_column")
            config.hash_filenames = backend_dict.get(
                "csv_hash_filenames",
                backend_dict.get("hash_filenames", config.hash_filenames),
            )
            config.shorten_filenames = backend_dict.get(
                "csv_shorten_filenames",
                backend_dict.get("shorten_filenames", config.shorten_filenames),
            )

        # AWS specific settings
        if config.backend_type in {"aws", "webshart"}:
            config.aws_bucket_name = backend_dict.get("aws_bucket_name")
            config.aws_region_name = backend_dict.get("aws_region_name")
            config.aws_endpoint_url = backend_dict.get("aws_endpoint_url")
            config.aws_access_key_id = backend_dict.get("aws_access_key_id")
            config.aws_secret_access_key = backend_dict.get("aws_secret_access_key")
            config.aws_session_token = backend_dict.get("aws_session_token")
            config.aws_max_pool_connections = backend_dict.get(
                "aws_max_pool_connections", _get_arg("aws_max_pool_connections")
            )

        # HuggingFace specific settings
        if config.backend_type == "huggingface":
            config.has_huggingface_block = "huggingface" in backend_dict
            hf_block = backend_dict.get("huggingface", {})
            config.dataset_name = backend_dict.get("dataset_name", hf_block.get("dataset_name"))
            config.dataset_config = backend_dict.get("dataset_config", hf_block.get("dataset_config"))
            config.data_files = backend_dict.get("data_files", hf_block.get("data_files"))
            config.split = backend_dict.get("split", hf_block.get("split", "train"))
            config.revision = backend_dict.get("revision", hf_block.get("revision"))
            config.image_column = backend_dict.get("image_column", hf_block.get("image_column", "image"))
            config.video_column = backend_dict.get("video_column", hf_block.get("video_column", "video"))
            config.audio_column = backend_dict.get("audio_column", hf_block.get("audio_column", "audio"))
            config.huggingface_cache_dir = hf_block.get("cache_dir", backend_dict.get("cache_dir"))
            config.huggingface_streaming = hf_block.get("streaming", backend_dict.get("streaming"))
            config.huggingface_num_proc = hf_block.get("num_proc", backend_dict.get("num_proc"))
            config.huggingface_composite_config = hf_block.get("composite_image_config")
            config.huggingface_auto_load = hf_block.get("auto_load", backend_dict.get("auto_load"))

        if config.backend_type == "webshart":
            if "filter_func" in backend_dict:
                config.config["filter_func"] = backend_dict["filter_func"]
            validators.validate_webshart_sampling_policy(backend_dict.get("webshart"))
            validators.validate_webshart_window_shards(backend_dict.get("webshart"))
            validators.validate_webshart_sampling_order(backend_dict.get("webshart"))
            validators.validate_webshart_shuffle_seed(backend_dict.get("webshart"))
            webshart_block = backend_dict.get("webshart") or {}
            limit = webshart_block.get("transform_cache_gb")
            if limit is not None and (type(limit) not in (int, float) or not 1 <= limit * 1024**3 < float("inf")):
                raise ValueError("webshart.transform_cache_gb must be a positive GiB limit.")
            if not isinstance(webshart_block.get("materialize_index", False), bool):
                raise ValueError("webshart.materialize_index must be a boolean.")
            config.webshart = webshart_block
            config.webshart_caption_key = webshart_block.get("caption_key")
            validators.validate_webshart_caption_key(config.webshart_caption_key)
            config.webshart_source = backend_dict.get("source", webshart_block.get("source"))
            config.webshart_metadata = backend_dict.get("metadata", webshart_block.get("metadata"))
            config.webshart_hf_token = backend_dict.get("hf_token", webshart_block.get("hf_token"))
            config.webshart_subfolder = backend_dict.get("subfolder", webshart_block.get("subfolder"))
            config.webshart_cache_dir = webshart_block.get("cache_dir", backend_dict.get("cache_dir"))
            config.webshart_shard_cache_gb = webshart_block.get("shard_cache_gb", backend_dict.get("shard_cache_gb"))
            config.webshart_parallel_downloads = webshart_block.get(
                "parallel_downloads", backend_dict.get("parallel_downloads")
            )
            config.webshart_buffer_size = webshart_block.get("buffer_size", backend_dict.get("buffer_size"))
            config.webshart_max_file_size = webshart_block.get("max_file_size", backend_dict.get("max_file_size"))
            optimize_captions = None
            for candidate in (
                backend_dict.get("webshart_optimize_captions"),
                backend_dict.get("webshart_optimise_captions"),
                webshart_block.get("optimize_captions"),
                webshart_block.get("optimise_captions"),
            ):
                if candidate is not None:
                    optimize_captions = bool(candidate)
                    break
            config.webshart_optimize_captions = optimize_captions

        config.vae_cache_clear_each_epoch = backend_dict.get("vae_cache_clear_each_epoch")
        config.delete_problematic_images = backend_dict.get("delete_problematic_images")
        probability = backend_dict.get("probability")
        config.probability = 1.0 if probability in (None, "") else float(probability)
        config.timestep_sampling_offset = (
            float(backend_dict.get("timestep_sampling_offset", 0.0)) if backend_dict.get("timestep_sampling_offset") else 0.0
        )
        config.repeats = int(backend_dict.get("repeats", 0)) if backend_dict.get("repeats") else 0
        config.disable_validation = backend_dict.get("disable_validation", False)
        train_batch_size = backend_dict.get("train_batch_size")
        if train_batch_size not in (None, ""):
            config.train_batch_size = parse_positive_train_batch_size(train_batch_size, config.id)
        if "hash_filenames" in backend_dict and config.backend_type != "csv":
            config.hash_filenames = backend_dict.get("hash_filenames")
        config.source_dataset_id = backend_dict.get("source_dataset_id")

        config.conditioning = backend_dict.get("conditioning")
        config.conditioning_config = backend_dict.get("conditioning_config")
        config.conditioning_data = backend_dict.get("conditioning_data")
        config.conditioning_type = backend_dict.get("conditioning_type")

        config.parquet = backend_dict.get("parquet")
        config.data_generator = backend_dict.get("data_generator")
        config.caption_file_extensions = backend_dict.get("caption_file_extensions")
        config.video = backend_dict.get("video")

        config.vae_cache_ondemand = bool(backend_dict.get("vae_cache_ondemand", False)) or config.vae_cache_disable
        vae_cache_disable_raw = backend_dict.get("vae_cache_disable", False)
        if isinstance(vae_cache_disable_raw, str):
            normalized = vae_cache_disable_raw.strip().lower()
            if normalized in {"true", "1", "yes", "on"}:
                vae_cache_disable_raw = True
            elif normalized in {"false", "0", "no", "off", ""}:
                vae_cache_disable_raw = False
        config.vae_cache_disable = bool(vae_cache_disable_raw)

        config.is_regularisation_data = backend_dict.get(
            "is_regularisation_data", backend_dict.get("is_regularization_data", False)
        )
        config.is_regularization_data = backend_dict.get(
            "is_regularization_data", backend_dict.get("is_regularisation_data", False)
        )

        compress_arg = backend_dict.get("compress_cache", None)
        if compress_arg is None:
            compress_arg = _get_arg("compress_disk_cache")
        if compress_arg is not None:
            config.compress_cache = bool(compress_arg)
            config.config["compress_cache"] = config.compress_cache

        config._convert_pixel_area_resolution(_get_arg("resolution", 1.0))

        config.apply_defaults(args)

        return config

    def __post_init__(self) -> None:
        super().__post_init__()
        self.vae_cache_disable = bool(self.vae_cache_disable)
        self.vae_cache_ondemand = bool(self.vae_cache_ondemand) or self.vae_cache_disable

    # compatibility helpers
    @property
    def type(self) -> str:
        return self.backend_type

    @type.setter
    def type(self, value: str) -> None:
        self.backend_type = value

    def _convert_pixel_area_resolution(self, base_resolution: Optional[Union[int, float]]) -> None:
        # convert pixel_area resolution to area units

        if self.resolution_type != "pixel_area":
            return

        pixel_edge = self.resolution if self.resolution is not None else base_resolution
        if pixel_edge is None:
            raise ValueError("Resolution type 'pixel_area' requires a numeric 'resolution' value to be provided.")

        try:
            pixel_edge_value = float(pixel_edge)
        except (TypeError, ValueError):
            raise ValueError("Resolution type 'pixel_area' requires the resolution value to be numeric.")

        baseline = float(base_resolution or 1.0)
        if baseline == 0:
            baseline = 1.0

        self.resolution = (pixel_edge_value * pixel_edge_value) / baseline

        def _convert_pixel_edge_to_megapixels(value: Optional[Union[int, float]]) -> Optional[Union[int, float]]:
            if value in (None, ""):
                return value
            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                return value
            if numeric_value <= 0 or numeric_value <= 10:
                return value
            return (numeric_value * numeric_value) / 1_000_000.0

        for field_name in ("maximum_image_size", "minimum_image_size", "target_downsample_size"):
            current_value = getattr(self, field_name, None)
            converted_value = _convert_pixel_edge_to_megapixels(current_value)
            setattr(self, field_name, converted_value)

        self.resolution_type = "area"

    def apply_defaults(self, args: Dict[str, Any]) -> None:
        if self.backend_type == "huggingface":
            if self.metadata_backend is None:
                self.metadata_backend = "huggingface"
            if self.caption_strategy is None:
                self.caption_strategy = "huggingface"
        elif self.backend_type == "webshart":
            if self.metadata_backend is None:
                self.metadata_backend = "webshart"
            if self.caption_strategy is None:
                self.caption_strategy = "webshart"

        self._apply_common_defaults(args)

        if self.vae_cache_ondemand:
            self.config["vae_cache_ondemand"] = True
        if self.vae_cache_disable:
            self.config["vae_cache_disable"] = True

    def validate(self, args: Dict[str, Any]) -> None:
        validators.validate_backend_id(self.id)
        if self.caption_file_extensions is not None:
            if (
                not isinstance(self.caption_file_extensions, list)
                or not self.caption_file_extensions
                or any(
                    not isinstance(extension, str) or not extension.lstrip(".").strip()
                    for extension in self.caption_file_extensions
                )
            ):
                raise ValueError("caption_file_extensions must be a non-empty list of file extensions.")
        if self.data_generator is not None:
            if self.dataset_type is not DatasetType.CAPTION:
                raise ValueError("data_generator is only valid for dataset_type=caption.")
            self.data_generator = validators.validate_caption_data_generator(self.data_generator)

        valid_types = [
            DatasetType.IMAGE,
            DatasetType.CONDITIONING,
            DatasetType.EVAL,
            DatasetType.VIDEO,
            DatasetType.CAPTION,
        ]
        validators.validate_dataset_type(self.dataset_type, valid_types, self.id)

        if self.dataset_type is DatasetType.CAPTION and str(self.backend_type).lower() == "csv":
            raise ValueError(
                f"(id={self.id}) Caption datasets cannot use CSV backends. "
                "Use local, AWS, Parquet, or Hugging Face storage that actually carries caption text."
            )

        self._validate_controlnet_requirements(args)

        validators.validate_crop_aspect(self.crop_aspect, self.crop_aspect_buckets, self.id)
        validators.validate_crop_aspect_buckets(self.crop_aspect, self.crop_aspect_buckets, self.id)
        validators.validate_crop_style(self.crop_style, self.id)

        validators.validate_image_size_constraints(
            self.maximum_image_size, self.target_downsample_size, self.resolution_type, args.get("model_family", ""), self.id
        )

        if self.resolution_type:
            validators.validate_resolution_type(self.resolution_type, self.id)

        validators.validate_caption_strategy_compatibility(
            self.caption_strategy or "", self.metadata_backend or "", self.backend_type, self.id
        )

        self._validate_backend_specific_settings()

        if self.dataset_type == DatasetType.VIDEO:
            self._validate_video_settings(args)

        validators.check_for_caption_filter_list_misuse(self.dataset_type, False, self.id)
        if self.train_batch_size is not None:
            self.train_batch_size = parse_positive_train_batch_size(self.train_batch_size, self.id)

    def _validate_controlnet_requirements(self, args: Dict[str, Any]) -> None:
        def _get_controlnet_flag(source: Any) -> Optional[bool]:
            if source is None:
                return None
            if isinstance(source, dict):
                return source.get("controlnet")
            return getattr(source, "controlnet", None)

        controlnet_enabled = _get_controlnet_flag(args)
        if controlnet_enabled is None and args is None:
            state_args = validators.StateTracker.get_args()
            controlnet_enabled = _get_controlnet_flag(state_args)

        if controlnet_enabled is None or controlnet_enabled is False:
            return

        if self.dataset_type == DatasetType.IMAGE and (self.conditioning_data is None and self.conditioning is None):
            raise ValueError(
                f"(id={self.id}) When training ControlNet, a conditioning block or conditioning_data string should be configured in your dataloader. See this link for more information: https://github.com/bghira/SimpleTuner/blob/main/documentation/CONTROLNET.md"
            )

    def _validate_backend_specific_settings(self) -> None:
        validators.validate_huggingface_backend_settings(
            self.backend_type, self.metadata_backend, self.caption_strategy, self.id
        )
        validators.validate_webshart_backend_settings(
            self.backend_type, self.metadata_backend, self.caption_strategy, self.id
        )

    def _validate_video_settings(self, args: Dict[str, Any]) -> None:
        if not self.video:
            self.video = {}

        if "num_frames" not in self.video:
            default_num_seconds = 5
            framerate = args.get("framerate", 30)
            video_duration_in_frames = framerate * default_num_seconds
            logger.warning(
                f"No `num_frames` was provided for video backend. Defaulting to {video_duration_in_frames} ({default_num_seconds} seconds @ {framerate}fps) to avoid memory implosion/explosion. Reduce value further for lower memory use."
            )
            self.video["num_frames"] = video_duration_in_frames

        if "min_frames" not in self.video:
            logger.warning(
                f"No `min_frames` was provided for video backend. Defaulting to {self.video['num_frames']} frames (num_frames). Reduce num_frames further for lower memory use."
            )
            self.video["min_frames"] = self.video["num_frames"]

        if "max_frames" not in self.video:
            logger.warning(
                f"No `max_frames` was provided for video backend. Set this value to avoid scanning huge video files."
            )

        model_family = args.get("model_family", "")
        model_flavour = str(args.get("model_flavour", "") or "")
        force_i2v = model_family in ["wan", "kandinsky5-video"] and model_flavour.startswith("i2v-")

        if force_i2v:
            if not self.video.get("is_i2v", False):
                logger.warning(
                    f"(id={self.id}) Forcing video->is_i2v=True for Wan flavour '{model_flavour}'. "
                    "Wan I2V models require image-to-video conditioning datasets."
                )
            self.video["is_i2v"] = True
        elif "is_i2v" not in self.video:
            if model_family in ["ltxvideo"]:
                logger.warning(
                    f"Setting is_i2v to True for model_family={model_family}. Set this manually to false to override."
                )
                self.video["is_i2v"] = True
            else:
                logger.warning(f"No value for is_i2v was supplied for your dataset. Assuming it is disabled.")
                self.video["is_i2v"] = False

        min_frames = self.video["min_frames"]
        num_frames = self.video["num_frames"]
        validators.validate_video_frame_settings(min_frames, num_frames, self.id)

    def _check_deprecated_settings(self) -> None:
        pass

    def to_dict(self) -> Dict[str, Any]:
        result = super().to_dict()

        config = result["config"]

        result["type"] = self.backend_type
        config["dataset_type"] = self.dataset_type.value

        config["crop"] = self.crop
        if self.pixel_size is not None:
            config["pixel_size"] = self.pixel_size
        if self.align_pixel_grid:
            config["align_pixel_grid"] = True
        if self.exclude_uniform_images:
            config["exclude_uniform_images"] = True
        config["crop_aspect"] = self.crop_aspect
        config["crop_style"] = self.crop_style
        config["disable_validation"] = self.disable_validation
        config["probability"] = self.probability
        config["timestep_sampling_offset"] = self.timestep_sampling_offset
        config["repeats"] = self.repeats
        if self.data_generator is not None:
            config["data_generator"] = self.data_generator
        if self.caption_file_extensions is not None:
            config["caption_file_extensions"] = self.caption_file_extensions
        config["instance_data_dir"] = self.instance_data_dir
        if self.train_batch_size is not None:
            config["train_batch_size"] = self.train_batch_size

        if self.crop_aspect_buckets is not None:
            config["crop_aspect_buckets"] = self.crop_aspect_buckets
        if self.vae_cache_clear_each_epoch is not None:
            config["vae_cache_clear_each_epoch"] = self.vae_cache_clear_each_epoch
        if self.delete_problematic_images is not None:
            config["delete_problematic_images"] = self.delete_problematic_images
        if self.vae_cache_ondemand:
            config["vae_cache_ondemand"] = True
        if self.vae_cache_disable:
            config["vae_cache_disable"] = True
        if self.hash_filenames is not None:
            config["hash_filenames"] = self.hash_filenames
        if self.shorten_filenames is not None:
            config["shorten_filenames"] = self.shorten_filenames
        if self.source_dataset_id is not None:
            config["source_dataset_id"] = self.source_dataset_id

        if self.minimum_image_size is not None:
            config["minimum_image_size"] = self.minimum_image_size
        if self.minimum_aspect_ratio is not None:
            config["minimum_aspect_ratio"] = self.minimum_aspect_ratio
        if self.maximum_aspect_ratio is not None:
            config["maximum_aspect_ratio"] = self.maximum_aspect_ratio
        if self.max_num_samples is not None:
            config["max_num_samples"] = self.max_num_samples

        if self.conditioning is not None:
            config["conditioning"] = self.conditioning
        if self.conditioning_config is not None:
            config["conditioning_config"] = self.conditioning_config

        if self.csv_cache_dir is not None:
            config["csv_cache_dir"] = self.csv_cache_dir
        if self.csv_file is not None:
            config["csv_file"] = self.csv_file
        if self.csv_caption_column is not None:
            config["csv_caption_column"] = self.csv_caption_column
        if self.csv_url_column is not None:
            config["csv_url_column"] = self.csv_url_column

        if self.backend_type == "aws":
            config["aws_bucket_name"] = self.aws_bucket_name
            config["aws_data_prefix"] = self.aws_data_prefix
            config["aws_region_name"] = self.aws_region_name
            config["aws_endpoint_url"] = self.aws_endpoint_url
            config["aws_access_key_id"] = self.aws_access_key_id
            config["aws_secret_access_key"] = self.aws_secret_access_key
            if self.aws_session_token is not None:
                config["aws_session_token"] = self.aws_session_token
            if self.aws_max_pool_connections is not None:
                config["aws_max_pool_connections"] = self.aws_max_pool_connections

        if self.backend_type == "huggingface":
            config["dataset_name"] = self.dataset_name
            config["dataset_config"] = self.dataset_config
            config["data_files"] = self.data_files
            config["split"] = self.split
            config["revision"] = self.revision
            config["image_column"] = self.image_column
            config["video_column"] = self.video_column
            config["audio_column"] = self.audio_column
            hf_config = config.setdefault("huggingface", {})
            if self.huggingface_cache_dir is not None:
                hf_config["cache_dir"] = self.huggingface_cache_dir
            if self.huggingface_streaming is not None:
                hf_config["streaming"] = self.huggingface_streaming
            if self.huggingface_num_proc is not None:
                hf_config["num_proc"] = self.huggingface_num_proc
            if self.huggingface_composite_config is not None:
                hf_config["composite_image_config"] = self.huggingface_composite_config
            if self.huggingface_auto_load is not None:
                hf_config["auto_load"] = self.huggingface_auto_load

        if self.backend_type == "webshart":
            for key in (
                "aws_region_name",
                "aws_endpoint_url",
                "aws_access_key_id",
                "aws_secret_access_key",
                "aws_session_token",
                "aws_max_pool_connections",
            ):
                if getattr(self, key) is not None:
                    config[key] = getattr(self, key)
            config["source"] = self.webshart_source
            if self.webshart_metadata is not None:
                config["metadata"] = self.webshart_metadata
            webshart_config = config.setdefault("webshart", {})
            for key in (
                "format",
                "revision",
                "metadata_revision",
                "manifest",
                "columns",
                "sampling_policy",
                "sampling_order",
                "window_shards",
                "shuffle_seed",
                "repacked_cache_gb",
                "transform_cache_gb",
                "materialize_index",
            ):
                if key in (self.webshart or {}):
                    webshart_config[key] = self.webshart[key]
            if self.webshart_cache_dir is not None:
                webshart_config["cache_dir"] = self.webshart_cache_dir
            if self.webshart_hf_token is not None:
                webshart_config["hf_token"] = self.webshart_hf_token
            if self.webshart_subfolder is not None:
                webshart_config["subfolder"] = self.webshart_subfolder
            if self.webshart_shard_cache_gb is not None:
                webshart_config["shard_cache_gb"] = self.webshart_shard_cache_gb
            if self.webshart_parallel_downloads is not None:
                webshart_config["parallel_downloads"] = self.webshart_parallel_downloads
            if self.webshart_buffer_size is not None:
                webshart_config["buffer_size"] = self.webshart_buffer_size
            if self.webshart_max_file_size is not None:
                webshart_config["max_file_size"] = self.webshart_max_file_size
            if self.webshart_optimize_captions is not None:
                webshart_config["optimize_captions"] = self.webshart_optimize_captions
            if self.webshart_caption_key is not None:
                webshart_config["caption_key"] = self.webshart_caption_key

        if self.video is not None:
            config["video"] = self.video
        if self.parquet is not None:
            config["parquet"] = self.parquet

        return result
