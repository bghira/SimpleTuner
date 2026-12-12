"""Training configuration shared by the Replicate client and Cog runner."""

import os
from pathlib import Path
from typing import Any

COG_NSFW_CLASSIFIER_MODELS = {
    "hf_falconsai": "Falconsai/nsfw_image_detection",
    "hf_adamcodd": "AdamCodd/vit-base-nsfw-detector",
    "hf_hoangtrung": "hoangtrung1801/nsfw-vit-model",
}
COG_NSFW_BAKED_ROOT = "/opt/nsfw-classifier-comparison"


def cog_nsfw_model_dir(model_key: str) -> Path:
    return Path(os.environ.get("NSFW_CLASSIFIER_MODEL_DIR", COG_NSFW_BAKED_ROOT)) / model_key


def cog_training_config(config: dict[str, Any]) -> dict[str, Any]:
    """Keep orchestrator agent settings out of standalone Cog training jobs."""
    return {key: value for key, value in config.items() if key not in ("agent_config", "--agent_config")}
