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
    """Omit orchestrator settings and blank model defaults before Cog serializes training arguments."""
    from simpletuner.simpletuner_sdk.server.services.field_registry import field_registry

    training = {}
    for key, value in config.items():
        name = key.removeprefix("--")
        if name == "agent_config":
            continue
        if value is None or (isinstance(value, str) and not value.strip()):
            field = field_registry.get_field(name)
            if field is not None and field.empty_select_uses_default:
                continue
        training[key] = value
    return training
