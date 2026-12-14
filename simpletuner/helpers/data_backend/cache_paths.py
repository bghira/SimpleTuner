"""Effective dataset cache paths shared by training and preflight."""

import os

from simpletuner.helpers.data_backend.dataset_types import DatasetType, ensure_dataset_type, get_arg_value


def default_vae_cache_dir(args, dataset_id, dataset_type):
    """Keep each dataset's default latent store in its own media namespace."""
    output_dir = get_arg_value(args, "output_dir") or os.path.join(os.getcwd(), ".simpletuner_output")
    model_family = get_arg_value(args, "model_family") or "unknown_model"
    media = ("audio",) if ensure_dataset_type(dataset_type) is DatasetType.AUDIO else ()
    return os.path.join(str(output_dir), "cache", *media, "vae", model_family, dataset_id)


def cache_only_directory(backend, args, dataset_type):
    """Resolve the cache root for a dedicated embedding or distillation store."""
    if dataset_type is DatasetType.DISTILLATION_CACHE:
        base = get_arg_value(args, "cache_dir", os.path.join(os.getcwd(), "cache"))
        return backend.get("cache_dir") or os.path.join(base, "distillation", backend["id"])

    default_key = "cache_dir_text" if dataset_type is DatasetType.TEXT_EMBEDS else "cache_dir_vae"
    return backend.get("cache_dir", get_arg_value(args, default_key))


def default_text_embed_backend(datasets, cache_dir, write_batch_size):
    """Build the implicit local text store with an unused dataset ID."""
    existing_ids = {backend.get("id") for backend in datasets if backend.get("id")}
    base_id = "text-embeds"
    candidate_id = base_id
    suffix = 1
    while candidate_id in existing_ids:
        candidate_id = f"{base_id}-{suffix}"
        suffix += 1

    return {
        "id": candidate_id,
        "type": "local",
        "dataset_type": "text_embeds",
        "cache_dir": cache_dir,
        "default": True,
        "write_batch_size": write_batch_size or 128,
    }
