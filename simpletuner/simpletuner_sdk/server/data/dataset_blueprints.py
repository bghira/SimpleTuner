"""Dataset blueprint metadata for configuration editors."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel

from ..utils.docs import docs_url


class DatasetFieldOption(BaseModel):
    value: str
    label: str
    hint: Optional[str] = None


class DatasetField(BaseModel):
    id: str
    label: str
    type: Literal["text", "number", "select", "toggle", "textarea"]
    description: Optional[str] = None
    required: bool = False
    placeholder: Optional[str] = None
    defaultValue: Optional[Any] = None
    options: Optional[List[DatasetFieldOption]] = None
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    advanced: bool = False
    editorGroup: Optional[str] = None
    shardFormat: Optional[Literal["tar", "parquet"]] = None
    datasetTypes: Optional[List[str]] = None


class BlueprintMetadata(BaseModel):
    tags: Optional[List[str]] = None
    docsUrl: Optional[str] = None


class BackendBlueprint(BaseModel):
    id: str
    backendType: str
    datasetTypes: List[str]
    label: str
    description: str
    defaults: Dict[str, Any]
    fields: List[DatasetField]
    metadata: Optional[BlueprintMetadata] = None


_BLUEPRINTS: List[BackendBlueprint] = [
    BackendBlueprint.model_validate(
        {
            "id": "local-image",
            "backendType": "local",
            "datasetTypes": ["image", "video", "caption"],
            "label": "local media backend",
            "description": "use filesystem folders or network mounts for primary training data",
            "defaults": {
                "type": "local",
                "metadata_backend": "discovery",
                "caption_strategy": "textfile",
                "resolution": 1024,
                "resolution_type": "pixel_area",
                "probability": 1,
                "timestep_sampling_offset": 0,
                "repeats": 0,
                "cache_dir_vae": "cache/vae",
            },
            "fields": [
                {
                    "id": "caption_file_extensions",
                    "label": "caption file extensions",
                    "type": "text",
                    "description": "Caption datasets only: source file extensions. Defaults to txt, json, jsonl; generated metadata files are always excluded.",
                    "placeholder": "txt, json, jsonl",
                    "advanced": True,
                },
                {
                    "id": "data_generator",
                    "label": "caption image generator",
                    "type": "textarea",
                    "description": "Caption datasets only: generate one image per caption and resolution before normal image training. Configure batch_size, resolutions, num_inference_steps, guidance_scale, seed, and optional output_dir.",
                    "placeholder": '{"batch_size": 1, "resolutions": ["1024x1024"], "num_inference_steps": 40, "guidance_scale": 1.0, "seed": 0}',
                    "advanced": True,
                },
                {
                    "id": "id",
                    "label": "dataset id",
                    "description": "unique identifier for this dataset",
                    "type": "text",
                    "required": True,
                    "placeholder": "my-dataset",
                },
                {
                    "id": "type",
                    "label": "backend type",
                    "description": "storage backend type",
                    "type": "select",
                    "defaultValue": "local",
                    "options": [
                        {"value": "local", "label": "local filesystem"},
                        {"value": "aws", "label": "AWS S3"},
                        {"value": "csv", "label": "CSV URL list"},
                        {"value": "huggingface", "label": "Hugging Face"},
                    ],
                },
                {
                    "id": "dataset_type",
                    "label": "dataset type",
                    "description": "type of data in this dataset",
                    "type": "select",
                    "defaultValue": "image",
                    "options": [
                        {"value": "image", "label": "image"},
                        {"value": "video", "label": "video"},
                        {"value": "conditioning", "label": "conditioning"},
                        {"value": "text_embeds", "label": "text embeds"},
                        {"value": "image_embeds", "label": "image embeds"},
                        {"value": "audio", "label": "audio"},
                        {"value": "caption", "label": "caption"},
                        {"value": "eval", "label": "eval"},
                    ],
                },
                {
                    "id": "instance_data_dir",
                    "label": "instance data path",
                    "description": "absolute path containing images or videos",
                    "type": "text",
                    "required": True,
                    "placeholder": "/data/training/images",
                },
                {
                    "id": "metadata_backend",
                    "label": "metadata backend",
                    "description": "select how captions and annotations are resolved",
                    "type": "select",
                    "defaultValue": "discovery",
                    "options": [
                        {"value": "discovery", "label": "discovery json"},
                        {"value": "json", "label": "static json"},
                        {"value": "parquet", "label": "parquet index"},
                        {"value": "csv", "label": "CSV index"},
                        {"value": "huggingface", "label": "Hugging Face dataset"},
                        {"value": "none", "label": "none"},
                    ],
                },
                {
                    "id": "caption_strategy",
                    "label": "caption strategy",
                    "description": "controls caption lookup priority",
                    "type": "select",
                    "defaultValue": "textfile",
                    "options": [
                        {"value": "textfile", "label": "text file"},
                        {"value": "csv", "label": "CSV"},
                        {"value": "parquet", "label": "parquet"},
                        {"value": "jsonl", "label": "JSON lines"},
                        {"value": "instanceprompt", "label": "instance prompt only"},
                    ],
                },
                {
                    "id": "probability",
                    "label": "sampling probability",
                    "description": "relative weight applied when mixing datasets",
                    "type": "number",
                    "defaultValue": 1,
                    "min": 0,
                    "step": 0.05,
                },
                {
                    "id": "timestep_sampling_offset",
                    "label": "timestep bias",
                    "description": "shift this dataset's flow-matching timestep sampling: negative favours low-noise (detail) steps, positive favours high-noise (structure) steps",
                    "type": "number",
                    "defaultValue": 0,
                    "step": 0.05,
                },
                {
                    "id": "repeats",
                    "label": "repeats",
                    "description": "optional repeat count when building the epoch plan",
                    "type": "number",
                    "defaultValue": 0,
                    "min": 0,
                    "step": 1,
                    "advanced": True,
                },
                {
                    "id": "cache_dir_vae",
                    "label": "vae cache directory",
                    "description": "directory used for cached vae latents",
                    "type": "text",
                    "placeholder": "cache/vae",
                    "advanced": True,
                },
                {
                    "id": "minimum_image_size",
                    "label": "min image size",
                    "description": "discard images smaller than this (match resolution type)",
                    "type": "number",
                    "advanced": True,
                    "min": 0,
                    "step": 1,
                },
                {
                    "id": "maximum_image_size",
                    "label": "max image size",
                    "description": "optional clamp before downsampling (match resolution type)",
                    "type": "number",
                    "advanced": True,
                    "min": 0,
                    "step": 1,
                },
                {
                    "id": "target_downsample_size",
                    "label": "target downsample",
                    "description": "secondary clamp for very large assets",
                    "type": "number",
                    "advanced": True,
                    "min": 0,
                    "step": 1,
                },
                {
                    "id": "align_pixel_grid",
                    "label": "align crops to pixel grid",
                    "description": "keep whole pixel cells at native scale",
                    "type": "toggle",
                    "defaultValue": False,
                    "datasetTypes": ["image"],
                    "advanced": True,
                },
                {
                    "id": "exclude_uniform_images",
                    "label": "skip solid-color images",
                    "description": "skip exact RGB solids during discovery or native Webshart sampling",
                    "type": "toggle",
                    "defaultValue": False,
                    "datasetTypes": ["image"],
                    "advanced": True,
                },
                {
                    "id": "crop",
                    "label": "enable cropping",
                    "description": "apply crop before resizing",
                    "type": "toggle",
                    "defaultValue": False,
                    "advanced": True,
                },
                {
                    "id": "crop_style",
                    "label": "crop style",
                    "type": "select",
                    "defaultValue": "random",
                    "options": [
                        {"value": "random", "label": "random"},
                        {"value": "center", "label": "center"},
                        {"value": "corner", "label": "corner"},
                        {"value": "face", "label": "face detection"},
                    ],
                    "advanced": True,
                },
                {
                    "id": "crop_aspect",
                    "label": "crop aspect",
                    "description": "aspect ratio behavior when cropping",
                    "type": "select",
                    "defaultValue": "square",
                    "options": [
                        {"value": "square", "label": "square"},
                        {"value": "preserve", "label": "preserve"},
                        {"value": "closest", "label": "closest bucket"},
                        {"value": "random", "label": "weighted buckets"},
                    ],
                    "advanced": True,
                },
                {
                    "id": "max_upscale_threshold",
                    "label": "max upscale",
                    "description": "maximum upscale factor (e.g. 0.5 = max 50% upscale)",
                    "type": "number",
                    "min": 0,
                    "max": 2,
                    "step": 0.1,
                    "advanced": True,
                },
                {
                    "id": "minimum_aspect_ratio",
                    "label": "min aspect ratio",
                    "description": "exclude images with aspect ratio below this value",
                    "type": "number",
                    "min": 0,
                    "step": 0.01,
                    "advanced": True,
                },
                {
                    "id": "maximum_aspect_ratio",
                    "label": "max aspect ratio",
                    "description": "exclude images with aspect ratio above this value",
                    "type": "number",
                    "min": 0,
                    "step": 0.01,
                    "advanced": True,
                },
                {
                    "id": "is_regularisation_data",
                    "label": "regularisation data",
                    "description": "use for prior preservation to prevent model drift",
                    "type": "toggle",
                    "defaultValue": False,
                    "advanced": True,
                },
                {
                    "id": "slider_strength",
                    "label": "slider strength",
                    "description": "slider LoRA concept strength (positive = add, negative = remove)",
                    "type": "number",
                    "step": 0.1,
                    "advanced": True,
                },
                {
                    "id": "vae_cache_clear_each_epoch",
                    "label": "clear VAE cache each epoch",
                    "description": "regenerate latents per epoch for random crop/aspect training",
                    "type": "toggle",
                    "defaultValue": False,
                    "advanced": True,
                },
                {
                    "id": "preserve_data_backend_cache",
                    "label": "preserve backend cache",
                    "description": "keep data backend cache between runs",
                    "type": "toggle",
                    "defaultValue": False,
                    "advanced": True,
                },
                {
                    "id": "delete_nsfw_images",
                    "label": "delete nsfw samples",
                    "description": "delete classifier-rejected samples from this backend when nsfw checks are enabled",
                    "type": "toggle",
                    "defaultValue": False,
                    "advanced": True,
                },
                {
                    "id": "instance_prompt",
                    "label": "instance prompt",
                    "description": "trigger word or prompt prepended to captions",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "prepend_instance_prompt",
                    "label": "prepend instance prompt",
                    "description": "add trigger word before each caption",
                    "type": "toggle",
                    "defaultValue": False,
                    "advanced": True,
                },
                {
                    "id": "text_embeds",
                    "label": "text embeds dataset",
                    "description": "link to text embeddings dataset",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "image_embeds",
                    "label": "image embeds dataset",
                    "description": "link to image embeddings dataset",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "conditioning_image_embeds",
                    "label": "conditioning image embeds",
                    "description": "link to conditioning image embeddings dataset (for I2V models)",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "cache_dir_conditioning_image_embeds",
                    "label": "conditioning embed cache dir",
                    "description": "cache directory for conditioning image embeddings",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "video_bucket_strategy",
                    "label": "video bucket strategy",
                    "description": "how to group videos into buckets (video datasets only)",
                    "type": "select",
                    "defaultValue": "aspect_ratio",
                    "options": [
                        {"value": "aspect_ratio", "label": "aspect ratio only"},
                        {"value": "resolution_frames", "label": "resolution@frames (WxH@F)"},
                    ],
                    "advanced": True,
                },
                {
                    "id": "video_frame_interval",
                    "label": "video frame interval",
                    "description": "frame count rounding interval for resolution_frames bucketing",
                    "type": "number",
                    "min": 1,
                    "step": 1,
                    "advanced": True,
                },
                {
                    "id": "video_num_frames",
                    "label": "video num frames",
                    "description": "target frame count for training (sets fixed bucket if using resolution_frames)",
                    "type": "number",
                    "min": 1,
                    "step": 1,
                    "advanced": True,
                },
                {
                    "id": "video_min_frames",
                    "label": "video min frames",
                    "description": "minimum frame count for videos (shorter videos are discarded)",
                    "type": "number",
                    "min": 1,
                    "step": 1,
                    "advanced": True,
                },
                {
                    "id": "video_max_frames",
                    "label": "video max frames",
                    "description": "maximum frame count for videos (longer videos are skipped during scan)",
                    "type": "number",
                    "min": 1,
                    "step": 1,
                    "advanced": True,
                },
                {
                    "id": "video_is_i2v",
                    "label": "video I2V mode",
                    "description": "enable image-to-video training mode",
                    "type": "toggle",
                    "defaultValue": False,
                    "advanced": True,
                },
            ],
            "metadata": {
                "tags": ["image", "local"],
                "docsUrl": docs_url("DATALOADER.md"),
            },
        }
    ),
    BackendBlueprint.model_validate(
        {
            "id": "local-audio",
            "backendType": "local",
            "datasetTypes": ["audio"],
            "label": "local audio backend",
            "description": "use filesystem folders for audio training data",
            "defaults": {
                "type": "local",
                "metadata_backend": "discovery",
                "caption_strategy": "textfile",
                "repeats": 0,
                "cache_dir_vae": "cache/audio/vae",
            },
            "fields": [
                {
                    "id": "id",
                    "label": "dataset id",
                    "description": "unique identifier for this dataset",
                    "type": "text",
                    "required": True,
                    "placeholder": "my-audio-dataset",
                },
                {
                    "id": "type",
                    "label": "backend type",
                    "description": "storage backend type",
                    "type": "select",
                    "defaultValue": "local",
                    "options": [
                        {"value": "local", "label": "local filesystem"},
                    ],
                },
                {
                    "id": "dataset_type",
                    "label": "dataset type",
                    "description": "type of data in this dataset",
                    "type": "select",
                    "defaultValue": "audio",
                    "options": [
                        {"value": "audio", "label": "audio"},
                    ],
                },
                {
                    "id": "instance_data_dir",
                    "label": "instance data path",
                    "description": "absolute path containing audio files",
                    "type": "text",
                    "required": True,
                    "placeholder": "/data/training/audio",
                },
                {
                    "id": "metadata_backend",
                    "label": "metadata backend",
                    "description": "select how captions and annotations are resolved",
                    "type": "select",
                    "defaultValue": "discovery",
                    "options": [
                        {"value": "discovery", "label": "discovery json"},
                        {"value": "json", "label": "static json"},
                        {"value": "none", "label": "none"},
                    ],
                },
                {
                    "id": "caption_strategy",
                    "label": "caption strategy",
                    "description": "controls caption lookup priority",
                    "type": "select",
                    "defaultValue": "textfile",
                    "options": [
                        {"value": "textfile", "label": "text file"},
                        {"value": "filename", "label": "filename"},
                        {"value": "csv", "label": "csv column"},
                        {"value": "huggingface", "label": "huggingface field"},
                        {"value": "parquet", "label": "parquet"},
                    ],
                },
                {
                    "id": "repeats",
                    "label": "repeats",
                    "description": "optional repeat count when building the epoch plan",
                    "type": "number",
                    "defaultValue": 0,
                    "min": 0,
                    "step": 1,
                    "advanced": True,
                },
                {
                    "id": "audio_min_duration_seconds",
                    "label": "min duration (s)",
                    "description": "minimum audio duration in seconds",
                    "type": "number",
                    "min": 0.1,
                    "step": 0.1,
                },
                {
                    "id": "audio_max_duration_seconds",
                    "label": "max duration (s)",
                    "description": "maximum audio duration in seconds",
                    "type": "number",
                    "min": 1,
                    "step": 0.5,
                },
                {
                    "id": "audio_channels",
                    "label": "channels",
                    "description": "number of audio channels (1 for mono, 2 for stereo)",
                    "type": "number",
                    "defaultValue": 1,
                    "min": 1,
                    "step": 1,
                    "advanced": True,
                },
                {
                    "id": "audio_duration_interval",
                    "label": "duration interval",
                    "description": "audio will be truncated to the nearest multiple of this value (seconds)",
                    "type": "number",
                    "defaultValue": 3.0,
                    "min": 0.1,
                    "step": 0.1,
                    "advanced": True,
                },
                {
                    "id": "audio_truncation_mode",
                    "label": "truncation mode",
                    "type": "select",
                    "defaultValue": "beginning",
                    "options": [
                        {"value": "beginning", "label": "beginning"},
                        {"value": "end", "label": "end"},
                        {"value": "random", "label": "random"},
                    ],
                    "advanced": True,
                },
                {
                    "id": "audio_audio_only",
                    "label": "audio-only training",
                    "description": "train only on audio without video (LTX-2 only)",
                    "type": "toggle",
                    "defaultValue": False,
                },
                {
                    "id": "data_transforms",
                    "label": "data transforms",
                    "description": "optional generated audio split configuration, such as identity_transfer",
                    "type": "textarea",
                    "placeholder": '[{"task":"identity_transfer","id":"voice-transfer","model":{"train_if_missing":true,"model_name":"Target voice RVC","hub_model_id":"org/target-voice-rvc","push_to_hub":false,"public":false}}]',
                    "advanced": True,
                },
                {
                    "id": "cache_dir_vae",
                    "label": "vae cache directory",
                    "description": "directory used for cached audio latents",
                    "type": "text",
                    "placeholder": "cache/audio/vae",
                    "advanced": True,
                },
            ],
            "metadata": {
                "tags": ["audio", "local"],
                "docsUrl": docs_url("DATALOADER.md#audio-datasets"),
            },
        }
    ),
    BackendBlueprint.model_validate(
        {
            "id": "local-text-embeds",
            "backendType": "local",
            "datasetTypes": ["text_embeds"],
            "label": "local text embeds",
            "description": "use cached text embeddings stored on disk",
            "defaults": {
                "type": "local",
                "metadata_backend": "json",
                "cache_dir": "cache/text_embeds",
                "default": False,
            },
            "fields": [
                {
                    "id": "id",
                    "label": "dataset id",
                    "description": "unique identifier for this dataset",
                    "type": "text",
                    "required": True,
                    "placeholder": "my-text-embeds",
                },
                {
                    "id": "type",
                    "label": "backend type",
                    "description": "storage backend type",
                    "type": "select",
                    "defaultValue": "local",
                    "options": [
                        {"value": "local", "label": "local filesystem"},
                    ],
                },
                {
                    "id": "dataset_type",
                    "label": "dataset type",
                    "description": "type of data in this dataset",
                    "type": "select",
                    "defaultValue": "text_embeds",
                    "options": [
                        {"value": "text_embeds", "label": "text embeds"},
                    ],
                },
                {
                    "id": "cache_dir",
                    "label": "cache directory",
                    "description": "path containing cached text embeddings",
                    "type": "text",
                    "required": True,
                    "placeholder": "cache/text_embeds",
                },
                {
                    "id": "default",
                    "label": "mark as default",
                    "description": "toggle if this dataset should provide captions when multiple text embeds exist",
                    "type": "toggle",
                    "defaultValue": False,
                },
                {
                    "id": "caption_filter_list",
                    "label": "caption filter list",
                    "description": "optional filter list file applied during sampling",
                    "type": "text",
                    "placeholder": "config/filter_list.json",
                    "advanced": True,
                },
                {
                    "id": "skip_file_discovery",
                    "label": "skip file discovery",
                    "description": "assume cache directory already contains valid manifests",
                    "type": "toggle",
                    "defaultValue": False,
                    "advanced": True,
                },
                {
                    "id": "write_batch_size",
                    "label": "write batch size",
                    "description": "batch size when writing embeddings to disk",
                    "type": "number",
                    "defaultValue": 128,
                    "min": 1,
                    "step": 1,
                    "advanced": True,
                },
                {
                    "id": "text_encoder_batch_size",
                    "label": "text encoder batch size",
                    "description": "batch size when precomputing uncached text embeddings",
                    "type": "number",
                    "defaultValue": 1,
                    "min": 1,
                    "step": 1,
                    "advanced": True,
                },
                {
                    "id": "preserve_data_backend_cache",
                    "label": "preserve backend cache",
                    "description": "keep data backend cache between runs",
                    "type": "toggle",
                    "defaultValue": False,
                    "advanced": True,
                },
            ],
            "metadata": {
                "tags": ["text_embeds", "local"],
                "docsUrl": docs_url("DATALOADER.md#text-embeds"),
            },
        }
    ),
    BackendBlueprint.model_validate(
        {
            "id": "huggingface-image",
            "backendType": "huggingface",
            "datasetTypes": ["image", "video", "audio", "caption"],
            "label": "hugging face dataset",
            "description": "load media from the Hugging Face Hub",
            "defaults": {
                "type": "huggingface",
                "metadata_backend": "huggingface",
                "caption_strategy": "huggingface",
                "split": "train",
            },
            "fields": [
                {
                    "id": "id",
                    "label": "dataset id",
                    "description": "unique identifier for this dataset",
                    "type": "text",
                    "required": True,
                    "placeholder": "my-hf-dataset",
                },
                {
                    "id": "type",
                    "label": "backend type",
                    "description": "storage backend type",
                    "type": "select",
                    "defaultValue": "huggingface",
                    "options": [
                        {"value": "huggingface", "label": "Hugging Face"},
                    ],
                },
                {
                    "id": "dataset_type",
                    "label": "dataset type",
                    "description": "type of data in this dataset",
                    "type": "select",
                    "defaultValue": "image",
                    "options": [
                        {"value": "image", "label": "image"},
                        {"value": "video", "label": "video"},
                        {"value": "audio", "label": "audio"},
                        {"value": "caption", "label": "caption"},
                    ],
                },
                {
                    "id": "dataset_name",
                    "label": "dataset repository",
                    "description": "hugging face repo id, eg. stabilityai/stable-diffusion",
                    "type": "text",
                    "required": True,
                    "placeholder": "owner/dataset",
                },
                {
                    "id": "split",
                    "label": "split",
                    "type": "text",
                    "defaultValue": "train",
                },
                {
                    "id": "image_column",
                    "label": "image column",
                    "type": "text",
                    "defaultValue": "image",
                    "datasetTypes": ["image"],
                },
                {
                    "id": "video_column",
                    "label": "video column",
                    "type": "text",
                    "defaultValue": "video",
                    "datasetTypes": ["video"],
                },
                {
                    "id": "audio_column",
                    "label": "audio column",
                    "type": "text",
                    "defaultValue": "audio",
                    "datasetTypes": ["audio", "video"],
                },
                {
                    "id": "caption_column",
                    "label": "caption column",
                    "description": "column containing captions",
                    "type": "text",
                    "defaultValue": "text",
                },
                {
                    "id": "dataset_config",
                    "label": "dataset config",
                    "description": "dataset configuration/subset name",
                    "type": "text",
                    "placeholder": "default",
                },
                {
                    "id": "streaming",
                    "label": "enable streaming",
                    "description": "toggle streaming to iterate without full download",
                    "type": "toggle",
                    "defaultValue": True,
                },
                {
                    "id": "auth_token",
                    "label": "auth token",
                    "description": "hugging face authentication token for private datasets",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "cache_dir",
                    "label": "dataset cache",
                    "description": "optional hugging face cache directory override",
                    "type": "text",
                    "placeholder": "cache/huggingface",
                    "advanced": True,
                },
                {
                    "id": "revision",
                    "label": "revision",
                    "description": "pin to a specific git revision or commit",
                    "type": "text",
                    "advanced": True,
                },
            ],
            "metadata": {
                "tags": ["image", "huggingface"],
                "docsUrl": "https://huggingface.co/docs",
            },
        }
    ),
    BackendBlueprint.model_validate(
        {
            "id": "webshart-image",
            "backendType": "webshart",
            "datasetTypes": ["image"],
            "label": "webshart dataset",
            "description": "load tar or Parquet image shards through webshart",
            "defaults": {
                "type": "webshart",
                "metadata_backend": "webshart",
                "caption_strategy": "webshart",
            },
            "fields": [
                {
                    "id": "id",
                    "label": "dataset id",
                    "description": "unique identifier for this dataset",
                    "type": "text",
                    "required": True,
                    "placeholder": "my-webshart-dataset",
                },
                {
                    "id": "type",
                    "label": "backend type",
                    "description": "storage backend type",
                    "type": "select",
                    "defaultValue": "webshart",
                    "options": [
                        {"value": "webshart", "label": "Webshart"},
                    ],
                },
                {
                    "id": "dataset_type",
                    "label": "dataset type",
                    "description": "type of data in this dataset",
                    "type": "select",
                    "defaultValue": "image",
                    "options": [
                        {"value": "image", "label": "image"},
                    ],
                },
                {
                    "id": "source",
                    "label": "dataset source",
                    "description": "local directory, hugging face repository, or S3 Parquet source",
                    "type": "text",
                    "required": True,
                    "placeholder": "laion/conceptual-captions-12m-webdataset",
                },
                {
                    "id": "webshart.subfolder",
                    "editorGroup": "location",
                    "label": "subfolder",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "webshart.buffer_size",
                    "editorGroup": "tar",
                    "shardFormat": "tar",
                    "label": "buffer size",
                    "type": "number",
                    "min": 1,
                    "step": 1,
                    "defaultValue": 100,
                    "advanced": True,
                },
                {
                    "id": "webshart.max_file_size",
                    "editorGroup": "tar",
                    "shardFormat": "tar",
                    "label": "maximum file size (bytes)",
                    "type": "number",
                    "min": 1,
                    "step": 1,
                    "defaultValue": 524288000,
                    "advanced": True,
                },
                {
                    "id": "webshart.format",
                    "editorGroup": "format",
                    "label": "shard format",
                    "type": "select",
                    "defaultValue": "tar",
                    "options": [{"value": "tar", "label": "Tar"}, {"value": "parquet", "label": "Parquet"}],
                },
                *[
                    {
                        "id": f"filter_func.max_{color}_fraction",
                        "label": f"maximum {color} pixel fraction",
                        "type": "number",
                        "min": 0,
                        "max": 1,
                        "step": 0.01,
                        "advanced": True,
                    }
                    for color in ("white", "black")
                ],
                {
                    "id": "webshart.sampling_policy",
                    "editorGroup": "sampling",
                    "label": "sampling policy",
                    "type": "select",
                    "options": [
                        {"value": "", "label": "Existing sampler"},
                        {"value": "global", "label": "Global shuffle"},
                        {"value": "shard_local", "label": "Shard-local"},
                        {"value": "rank_shard_local", "label": "Rank-owned shards"},
                    ],
                },
                {
                    "id": "webshart.window_shards",
                    "editorGroup": "sampling",
                    "label": "shards per sampling window",
                    "max": 9007199254740991,
                    "placeholder": "4",
                    "description": "Shard-local sampling groups four shards by default. Rank-owned or explicitly seeded traversal uses one.",
                    "type": "number",
                    "min": 1,
                    "step": 1,
                    "advanced": True,
                },
                {
                    "id": "webshart.sampling_order",
                    "editorGroup": "sampling",
                    "label": "training sample order",
                    "defaultValue": "sequential",
                    "description": "Shard-local sampling defaults to sequential order.",
                    "type": "select",
                    "advanced": True,
                    "options": [
                        {"value": "sequential", "label": "Sequential"},
                        {"value": "shuffled", "label": "Shuffled"},
                    ],
                },
                {
                    "id": "webshart.shuffle_seed",
                    "editorGroup": "sampling",
                    "label": "shard shuffle seed",
                    "min": 0,
                    "max": 9007199254740991,
                    "step": 1,
                    "description": "Optional base seed for independent shard traversal on each data rank and epoch.",
                    "type": "number",
                    "advanced": True,
                },
                {
                    "id": "webshart.revision",
                    "editorGroup": "location",
                    "shardFormat": "parquet",
                    "label": "Hub source revision",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "webshart.metadata_revision",
                    "editorGroup": "location",
                    "shardFormat": "parquet",
                    "label": "Hub metadata revision",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "webshart.manifest",
                    "editorGroup": "location",
                    "shardFormat": "parquet",
                    "label": "capture manifest",
                    "description": "optional source-relative image capture descriptor, such as combined/dataset.json",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "webshart.columns.image",
                    "editorGroup": "mapping",
                    "shardFormat": "parquet",
                    "label": "image column",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "webshart.columns.captions",
                    "editorGroup": "mapping",
                    "shardFormat": "parquet",
                    "label": "captions column",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "webshart.columns.width",
                    "editorGroup": "mapping",
                    "shardFormat": "parquet",
                    "label": "width column",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "webshart.columns.height",
                    "editorGroup": "mapping",
                    "shardFormat": "parquet",
                    "label": "height column",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "aws_region_name",
                    "editorGroup": "s3",
                    "shardFormat": "parquet",
                    "label": "S3 region",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "aws_endpoint_url",
                    "editorGroup": "s3",
                    "shardFormat": "parquet",
                    "label": "S3 endpoint",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "aws_access_key_id",
                    "editorGroup": "s3",
                    "shardFormat": "parquet",
                    "label": "AWS access key ID",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "aws_secret_access_key",
                    "editorGroup": "s3",
                    "shardFormat": "parquet",
                    "label": "AWS secret access key",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "aws_session_token",
                    "editorGroup": "s3",
                    "shardFormat": "parquet",
                    "label": "AWS session token",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "aws_max_pool_connections",
                    "editorGroup": "s3",
                    "shardFormat": "parquet",
                    "label": "S3 concurrent requests",
                    "type": "number",
                    "min": 1,
                    "defaultValue": 32,
                    "advanced": True,
                },
                {
                    "id": "metadata",
                    "label": "metadata source",
                    "description": "optional separate metadata directory, repository, or URL prefix; Webshart follows shard subfolders such as data/",
                    "type": "text",
                    "advanced": True,
                    "placeholder": "webshart/conceptual-captions-12m-webdataset-metadata",
                },
                {
                    "id": "webshart.cache_dir",
                    "editorGroup": "paths",
                    "label": "dataset cache",
                    "description": "cache root for webshart metadata, shard cache, and SimpleTuner metadata",
                    "type": "text",
                    "placeholder": "cache/webshart",
                    "advanced": True,
                },
                {
                    "id": "webshart.metadata_cache_dir",
                    "editorGroup": "paths",
                    "label": "metadata cache directory",
                    "description": "Storage for the shard catalogue and capture manifest index. Defaults to metadata_cache under the dataset cache.",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "webshart.shard_cache_dir",
                    "editorGroup": "paths",
                    "label": "shard cache directory",
                    "description": "Storage for downloaded shards. Defaults to shard_cache under the dataset cache. Use {rank_group:2} in the path to group adjacent ranks with the same shard order.",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "webshart.shard_cache_gb",
                    "editorGroup": "downloads",
                    "label": "shard cache (GiB)",
                    "description": "Use zero for range reads. Clear to use the default shard cache.",
                    "type": "number",
                    "defaultValue": 25,
                    "min": 0,
                    "step": 0.001,
                    "advanced": True,
                },
                {
                    "id": "webshart.parallel_downloads",
                    "editorGroup": "downloads",
                    "label": "parallel downloads",
                    "description": "Number of shards WebShart can download at once.",
                    "type": "number",
                    "defaultValue": 4,
                    "min": 1,
                    "step": 1,
                    "advanced": True,
                },
                {
                    "id": "webshart.transform_cache_gb",
                    "editorGroup": "downloads",
                    "shardFormat": "parquet",
                    "label": "transform cache (GiB)",
                    "description": "Limit the space used for cached Parquet transforms.",
                    "type": "number",
                    "min": 0.001,
                    "step": 0.001,
                    "advanced": True,
                },
                {
                    "id": "webshart.materialize_index",
                    "editorGroup": "sampling",
                    "label": "prepare the complete index",
                    "description": "prepare membership and geometry before training instead of opening windows on demand",
                    "type": "toggle",
                    "advanced": True,
                },
                {
                    "id": "webshart.repacked_cache_gb",
                    "editorGroup": "downloads",
                    "shardFormat": "parquet",
                    "label": "repacked image cache (GiB)",
                    "placeholder": "0",
                    "description": "additional disk budget for small-page copies of Hub Parquet shards",
                    "type": "number",
                    "min": 0,
                    "step": 1,
                    "advanced": True,
                },
                {
                    "id": "webshart_optimize_captions",
                    "editorGroup": "captions",
                    "shardFormat": "tar",
                    "label": "optimize captions",
                    "description": "coalesce .txt/.json sidecar captions into the local webshart metadata cache at startup, avoiding per-sample range reads",
                    "type": "toggle",
                    "defaultValue": False,
                    "advanced": True,
                },
            ],
            "metadata": {
                "tags": ["image", "webshart"],
                "docsUrl": docs_url("DATALOADER.md#webshart-datasets"),
            },
        }
    ),
    BackendBlueprint.model_validate(
        {
            "id": "csv-image",
            "backendType": "csv",
            "datasetTypes": ["image", "video"],
            "label": "csv manifest",
            "description": "drive image datasets via url/caption csv manifests",
            "defaults": {
                "type": "csv",
                "metadata_backend": "csv",
                "caption_strategy": "csv",
            },
            "fields": [
                {
                    "id": "id",
                    "label": "dataset id",
                    "description": "unique identifier for this dataset",
                    "type": "text",
                    "required": True,
                    "placeholder": "my-csv-dataset",
                },
                {
                    "id": "type",
                    "label": "backend type",
                    "description": "storage backend type",
                    "type": "select",
                    "defaultValue": "csv",
                    "options": [
                        {"value": "csv", "label": "CSV URL list"},
                    ],
                },
                {
                    "id": "dataset_type",
                    "label": "dataset type",
                    "description": "type of data in this dataset",
                    "type": "select",
                    "defaultValue": "image",
                    "options": [
                        {"value": "image", "label": "image"},
                    ],
                },
                {
                    "id": "csv_file",
                    "label": "csv file path",
                    "description": "path to the csv manifest",
                    "type": "text",
                    "required": True,
                    "placeholder": "config/dataset.csv",
                },
                {
                    "id": "csv_caption_column",
                    "label": "caption column",
                    "type": "text",
                    "defaultValue": "caption",
                },
                {
                    "id": "csv_url_column",
                    "label": "asset column",
                    "type": "text",
                    "defaultValue": "url",
                },
                {
                    "id": "csv_cache_dir",
                    "label": "download cache",
                    "description": "directory used when caching remote assets",
                    "type": "text",
                    "placeholder": "cache/csv",
                    "advanced": True,
                },
                {
                    "id": "delete_nsfw_images",
                    "label": "delete nsfw samples",
                    "description": "delete classifier-rejected cached samples when nsfw checks are enabled",
                    "type": "toggle",
                    "defaultValue": False,
                    "advanced": True,
                },
            ],
            "metadata": {
                "tags": ["image", "csv"],
                "docsUrl": docs_url("DATALOADER.md#csv-datasets"),
            },
        }
    ),
    BackendBlueprint.model_validate(
        {
            "id": "aws-image",
            "backendType": "aws",
            "datasetTypes": ["image", "video", "caption"],
            "label": "aws s3 bucket",
            "description": "pull media from an s3 bucket using botocore",
            "defaults": {
                "type": "aws",
                "metadata_backend": "discovery",
                "caption_strategy": "textfile",
            },
            "fields": [
                {
                    "id": "id",
                    "label": "dataset id",
                    "description": "unique identifier for this dataset",
                    "type": "text",
                    "required": True,
                    "placeholder": "my-s3-dataset",
                },
                {
                    "id": "type",
                    "label": "backend type",
                    "description": "storage backend type",
                    "type": "select",
                    "defaultValue": "aws",
                    "options": [
                        {"value": "aws", "label": "AWS S3"},
                    ],
                },
                {
                    "id": "dataset_type",
                    "label": "dataset type",
                    "description": "type of data in this dataset",
                    "type": "select",
                    "defaultValue": "image",
                    "options": [
                        {"value": "image", "label": "image"},
                    ],
                },
                {
                    "id": "aws_bucket_name",
                    "label": "bucket name",
                    "type": "text",
                    "required": True,
                    "placeholder": "simpletuner-datasets",
                },
                {
                    "id": "aws_data_prefix",
                    "label": "bucket prefix",
                    "type": "text",
                    "placeholder": "train/images, regularisation/images",
                },
                {
                    "id": "aws_region_name",
                    "label": "region",
                    "type": "text",
                    "placeholder": "us-east-1",
                },
                {
                    "id": "aws_endpoint_url",
                    "label": "endpoint url",
                    "type": "text",
                    "placeholder": "https://s3.us-east-1.amazonaws.com",
                    "advanced": True,
                },
                {
                    "id": "aws_access_key_id",
                    "label": "access key id",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "aws_secret_access_key",
                    "label": "secret access key",
                    "type": "text",
                    "advanced": True,
                },
                {
                    "id": "aws_max_pool_connections",
                    "label": "max pool connections",
                    "type": "number",
                    "advanced": True,
                    "min": 1,
                    "step": 1,
                },
                {
                    "id": "delete_nsfw_images",
                    "label": "delete nsfw samples",
                    "description": "delete classifier-rejected samples from S3 when nsfw checks are enabled",
                    "type": "toggle",
                    "defaultValue": False,
                    "advanced": True,
                },
            ],
            "metadata": {
                "tags": ["image", "aws"],
                "docsUrl": docs_url("DATALOADER.md#aws-datasets"),
            },
        }
    ),
]


def _create_local_auxiliary_blueprint() -> BackendBlueprint:
    source = next(blueprint for blueprint in _BLUEPRINTS if blueprint.id == "local-image")
    blueprint = source.model_copy(deep=True)
    blueprint.id = "local-auxiliary"
    blueprint.datasetTypes = ["conditioning", "eval"]
    blueprint.label = "local auxiliary media backend"
    blueprint.description = "use filesystem folders or network mounts for paired conditioning or evaluation data"
    blueprint.metadata = BlueprintMetadata(
        tags=["conditioning", "eval", "local"],
        docsUrl=docs_url("DATALOADER.md"),
    )
    return blueprint


_BLUEPRINTS.append(_create_local_auxiliary_blueprint())


def _memory_filesystem_fields() -> List[DatasetField]:
    return [
        DatasetField(
            id="memory_filesystem_path",
            editorGroup="memory",
            label="memory filesystem path",
            description="empty directory used as the memory filesystem mount",
            type="text",
            placeholder="/mnt/simpletuner-memory/my-cache",
            advanced=True,
        ),
        DatasetField(
            id="memory_filesystem_size",
            editorGroup="memory",
            label="memory filesystem size",
            description="capacity such as 64G; required on macOS, while Linux also accepts values such as 80%",
            type="text",
            placeholder="64G",
            advanced=True,
        ),
        DatasetField(
            id="memory_filesystem_sudo",
            editorGroup="memory",
            label="use sudo on Linux",
            description="run Linux mount and unmount through non-interactive sudo when not root",
            type="toggle",
            defaultValue=False,
            advanced=True,
        ),
    ]


def _create_memory_text_embed_blueprint() -> BackendBlueprint:
    source = next(blueprint for blueprint in _BLUEPRINTS if blueprint.id == "local-text-embeds")
    blueprint = source.model_copy(deep=True)
    blueprint.id = "memory-text-embeds"
    blueprint.backendType = "memory"
    blueprint.label = "memory text embeds"
    blueprint.description = "preload and write text embedding cache files in a memory filesystem"
    blueprint.defaults["type"] = "memory"

    for field in blueprint.fields:
        if field.id == "type":
            field.defaultValue = "memory"
            field.options = [DatasetFieldOption(value="memory", label="memory filesystem")]

    blueprint.fields.extend(_memory_filesystem_fields())
    blueprint.metadata = BlueprintMetadata(
        tags=["text_embeds", "memory", "tmpfs", "ramdisk"],
        docsUrl=docs_url("DATALOADER.md#memory-tmpfs-and-ram-disk-backends"),
    )
    return blueprint


_BLUEPRINTS.extend(
    [
        _create_memory_text_embed_blueprint(),
        BackendBlueprint(
            id="memory-image-embeds",
            backendType="memory",
            datasetTypes=["image_embeds"],
            label="memory image embeds",
            description="preload and write VAE embedding cache files in a memory filesystem",
            defaults={
                "type": "memory",
                "cache_dir": "cache/vae",
            },
            fields=[
                DatasetField(
                    id="id",
                    label="dataset id",
                    description="unique identifier for this cache",
                    type="text",
                    required=True,
                    placeholder="my-image-embeds",
                ),
                DatasetField(
                    id="type",
                    label="backend type",
                    description="storage backend type",
                    type="select",
                    defaultValue="memory",
                    options=[DatasetFieldOption(value="memory", label="memory filesystem")],
                ),
                DatasetField(
                    id="dataset_type",
                    label="dataset type",
                    description="type of data in this dataset",
                    type="select",
                    defaultValue="image_embeds",
                    options=[DatasetFieldOption(value="image_embeds", label="image embeds")],
                ),
                DatasetField(
                    id="cache_dir",
                    label="cache directory",
                    description="source directory containing cached VAE embeddings",
                    type="text",
                    required=True,
                    placeholder="cache/vae",
                ),
                DatasetField(
                    id="preserve_data_backend_cache",
                    label="preserve backend cache",
                    description="keep data backend cache metadata between runs",
                    type="toggle",
                    defaultValue=False,
                    advanced=True,
                ),
                DatasetField(
                    id="vae_cache_clear_each_epoch",
                    label="clear cache each epoch",
                    description="clear VAE cache entries after each training epoch",
                    type="toggle",
                    defaultValue=False,
                    advanced=True,
                ),
                *_memory_filesystem_fields(),
            ],
            metadata=BlueprintMetadata(
                tags=["image_embeds", "memory", "tmpfs", "ramdisk"],
                docsUrl=docs_url("DATALOADER.md#memory-tmpfs-and-ram-disk-backends"),
            ),
        ),
    ]
)


_MEDIA_DATASET_FIELDS = (
    DatasetField(
        id="resolution",
        label="base resolution",
        description="one pixel or megapixel target, or comma-separated targets with separate VAE caches",
        type="text",
        defaultValue=1024,
        placeholder="768, 1024",
        datasetTypes=["image", "video", "conditioning", "eval"],
    ),
    DatasetField(
        id="resolution_type",
        label="resolution type",
        type="select",
        defaultValue="pixel",
        options=[
            DatasetFieldOption(value="pixel", label="pixel edge"),
            DatasetFieldOption(value="pixel_area", label="pixel area"),
            DatasetFieldOption(value="area", label="megapixels"),
        ],
        datasetTypes=["image", "video", "conditioning", "eval"],
    ),
    DatasetField(
        id="pixel_size",
        label="default pixel size",
        description="cell width in pixels for unlabelled images in pixel-conditioned models",
        type="number",
        min=1,
        step=1,
        datasetTypes=["image"],
        advanced=True,
    ),
    DatasetField(
        id="train_batch_size",
        label="train batch size",
        description="one positive integer, or comma-separated sizes in resolution order for image and video datasets",
        type="text",
        placeholder="Use global",
        datasetTypes=["image", "video", "audio", "caption", "text", "decision"],
        advanced=True,
    ),
    DatasetField(
        id="disable_validation",
        label="exclude from validation samples",
        description="keep training with this dataset without sampling inputs from it for validation",
        type="toggle",
        defaultValue=False,
        datasetTypes=["image", "video", "audio", "eval"],
        advanced=True,
    ),
    DatasetField(
        id="compress_cache",
        label="compress disk cache",
        description="override --compress_disk_cache for this dataset; leave unset to inherit the training setting",
        type="toggle",
        advanced=True,
    ),
)

for _blueprint in _BLUEPRINTS:
    if not set(_blueprint.datasetTypes).issubset({"text_embeds", "image_embeds"}):
        _blueprint.fields.extend(
            field
            for field in _MEDIA_DATASET_FIELDS
            if not field.datasetTypes or set(field.datasetTypes).intersection(_blueprint.datasetTypes)
        )


for _record_type in ("text", "decision"):
    _record_fields = {"repeats", "probability", "train_batch_size"}
    _BLUEPRINTS.append(
        BackendBlueprint(
            id=f"local-{_record_type}",
            backendType="local",
            datasetTypes=[_record_type],
            label=f"local {_record_type}",
            description=(
                "read decision records with optional images and videos from local JSONL, JSON or Parquet"
                if _record_type == "decision"
                else "read text, chats, tool calls and local media from JSONL, JSON, CSV or Parquet"
            ),
            defaults={"type": "local", "shuffle": True, "repeats": 0},
            fields=[
                DatasetField(id="id", label="dataset ID", type="text", required=True),
                DatasetField(id="instance_data_dir", label="Dataset folder", type="text", required=True),
                DatasetField(
                    id="record_file",
                    label="Record file",
                    type="text",
                    description="Select one file relative to the folder. Leave empty to read all JSONL files.",
                ),
                DatasetField(id="shuffle", label="shuffle each epoch", type="toggle", defaultValue=True),
                *[field.model_copy(deep=True) for field in _BLUEPRINTS[0].fields if field.id in _record_fields],
            ],
        )
    )


def get_dataset_blueprints() -> List[BackendBlueprint]:
    """Return a deep copy of available dataset blueprints."""
    return [blueprint.model_copy(deep=True) for blueprint in _BLUEPRINTS]


def get_blueprint_lookup() -> Dict[Tuple[str, str], BackendBlueprint]:
    """Return a mapping of (backendType, datasetType) -> blueprint."""
    lookup: Dict[Tuple[str, str], BackendBlueprint] = {}
    for blueprint in _BLUEPRINTS:
        for dataset_type in blueprint.datasetTypes:
            lookup[(blueprint.backendType, dataset_type)] = blueprint.model_copy(deep=True)
    return lookup


def find_blueprint(backend_type: str, dataset_type: str) -> Optional[BackendBlueprint]:
    """Lookup a blueprint for the given backend and dataset type."""
    for blueprint in _BLUEPRINTS:
        if blueprint.backendType != backend_type:
            continue
        if dataset_type in blueprint.datasetTypes:
            return blueprint.model_copy(deep=True)
    return None
