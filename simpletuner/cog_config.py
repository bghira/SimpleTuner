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


def needs_default_vit_processor(model_id: str | Path) -> bool:
    # This 224px ViT ships weights and model config without a processor.
    baked_dir = cog_nsfw_model_dir("hf_hoangtrung")
    return model_id == COG_NSFW_CLASSIFIER_MODELS["hf_hoangtrung"] or (
        Path(model_id) == baked_dir
        and not (baked_dir / "preprocessor_config.json").exists()
        and not (baked_dir / "processor_config.json").exists()
    )


def bake_cog_nsfw_models() -> None:
    """Download Cog classifiers and verify their image processors work offline."""
    from huggingface_hub import snapshot_download
    from transformers import AutoImageProcessor, ViTImageProcessor

    for key, repo_id in COG_NSFW_CLASSIFIER_MODELS.items():
        model_dir = cog_nsfw_model_dir(key)
        snapshot_download(repo_id=repo_id, allow_patterns=["*.json", "*.safetensors", "*.bin", "*.txt"], local_dir=model_dir)
        if needs_default_vit_processor(model_dir):
            ViTImageProcessor().save_pretrained(model_dir)
        AutoImageProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)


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
