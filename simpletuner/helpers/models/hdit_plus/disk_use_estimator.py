import json
import math
from pathlib import Path

from safetensors import SafetensorError

from simpletuner.helpers.configuration.cli_utils import _is_truthy
from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator, cached_shapes


def transformer_source(config):
    """Use the same checkpoint and subfolder as HDiTPlus._checkpoint_config."""
    config = {key.removeprefix("--"): value for key, value in config.items()}
    if config.get("model_family") != "hdit_plus" or config.get("model_type", "full") != "full":
        return None
    if any(_is_truthy(config.get(key)) for key in ("train_text_encoder", "controlnet")):
        return None
    override = config.get("pretrained_transformer_model_name_or_path")
    source = override or config.get("pretrained_model_name_or_path")
    if not source:
        return None
    folder = config.get("pretrained_transformer_subfolder", "transformer") if override else "transformer"
    if str(folder).lower() == "none":
        folder = ""
    if (
        not isinstance(source, str)
        or not isinstance(folder, str)
        or Path(folder).is_absolute()
        or ".." in Path(folder).parts
    ):
        raise ValueError("Invalid transformer subfolder")
    return source, folder


def local_model_inventory(source, folder, *, root=None, unrestricted=False):
    """Count full HDiT+ weights from headers without materializing the tensors."""
    path = Path(source)
    if not path.is_absolute():
        return None
    single = path.suffix == ".safetensors"
    directory = path.resolve().parent if single else (path / folder).resolve()
    if not unrestricted and (not root or not directory.is_relative_to(root)):
        return None
    files = [path] if single else list(directory.glob("*.safetensors"))
    if not files or any(f.is_symlink() or not f.is_file() for f in files):
        return None
    try:
        sizes = sum(f.stat().st_size for f in files)
        shapes = dict(cached_shapes(files))
        if not single:
            index = directory / "diffusion_pytorch_model.safetensors.index.json"
            if index.is_symlink():
                return None
            if index.is_file():
                manifest = json.loads(index.read_bytes())
                mapping = manifest.get("weight_map") if isinstance(manifest, dict) else None
                if not isinstance(mapping, dict) or mapping.keys() != shapes.keys():
                    return None
    except (OSError, SafetensorError, ValueError):
        return None
    parameters = sum(math.prod(shape) for shape in shapes.values())
    if parameters:
        return {"model_bytes": sizes, "trainable_parameters": parameters}


def job_model_inventory(config_path):
    """Read only the source recorded in this worker's staged job configuration."""
    source = transformer_source(json.loads(config_path.read_text(encoding="utf-8")))
    if source:
        return local_model_inventory(*source, unrestricted=True)


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 0

    def text_bytes(self, dataset):
        # SigLIP and UMT5 streams.
        return (256 * 1152 + 512 * 768) * self.weight_bytes
