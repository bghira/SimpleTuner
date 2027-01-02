from __future__ import annotations

import json
import logging
import os
import re
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import scipy.io.wavfile
import torch
from diffusers.utils.export_utils import export_to_gif
from huggingface_hub.utils import HFValidationError, validate_repo_id
from PIL import Image

from simpletuner.helpers.configuration.sanitization import make_public_config_serializable
from simpletuner.helpers.data_backend.dataset_types import DatasetType, ensure_dataset_type
from simpletuner.helpers.models.common import AudioModelFoundation, ModelFoundation
from simpletuner.helpers.models.qwen4 import QWEN4_FAMILIES
from simpletuner.helpers.training.state_tracker import StateTracker
from simpletuner.helpers.training.validation_images import save_image_with_validation_format

if TYPE_CHECKING:
    from simpletuner.helpers.data_backend.dataset_runtime import DatasetRuntime

logger = logging.getLogger(__name__)
from simpletuner.helpers.training.multi_process import should_log

if should_log():
    logger.setLevel(os.environ.get("SIMPLETUNER_LOG_LEVEL", "INFO"))
else:
    logger.setLevel("ERROR")

lora_mode_labels = {
    "singlora": "SingLoRA",
    "standard": "Standard",
}
licenses = {
    "sd1x": "openrail++",
    "sd2x": "openrail++",
    "sd3": "stabilityai-ai-community",
    "sdxl": "creativeml-openrail-m",
    "flux": "flux-1-dev-non-commercial-license",
    "pixart_sigma": "openrail++",
    "kolors": "apache-2.0",
    "solstice": "apache-2.0",
}
allowed_licenses = [
    "apache-2.0",
    "mit",
    "openrail",
    "bigscience-openrail-m",
    "creativeml-openrail-m",
    "bigscience-bloom-rail-1.0",
    "bigcode-openrail-m",
    "afl-3.0",
    "artistic-2.0",
    "bsl-1.0",
    "bsd",
    "bsd-2-clause",
    "bsd-3-clause",
    "bsd-3-clause-clear",
    "c-uda",
    "cc",
    "cc0-1.0",
    "cc-by-2.0",
    "cc-by-2.5",
    "cc-by-3.0",
    "cc-by-4.0",
    "cc-by-sa-3.0",
    "cc-by-sa-4.0",
    "cc-by-nc-2.0",
    "cc-by-nc-3.0",
    "cc-by-nc-4.0",
    "cc-by-nd-4.0",
    "cc-by-nc-nd-3.0",
    "cc-by-nc-nd-4.0",
    "cc-by-nc-sa-2.0",
    "cc-by-nc-sa-3.0",
    "cc-by-nc-sa-4.0",
    "cdla-sharing-1.0",
    "cdla-permissive-1.0",
    "cdla-permissive-2.0",
    "wtfpl",
    "ecl-2.0",
    "epl-1.0",
    "epl-2.0",
    "etalab-2.0",
    "eupl-1.1",
    "agpl-3.0",
    "gfdl",
    "gpl",
    "gpl-2.0",
    "gpl-3.0",
    "lgpl",
    "lgpl-2.1",
    "lgpl-3.0",
    "isc",
    "lppl-1.3c",
    "ms-pl",
    "apple-ascl",
    "mpl-2.0",
    "odc-by",
    "odbl",
    "openrail++",
    "osl-3.0",
    "postgresql",
    "ofl-1.1",
    "ncsa",
    "unlicense",
    "zlib",
    "pddl",
    "lgpl-lr",
    "deepfloyd-if-license",
    "llama2",
    "llama3",
    "llama3.1",
    "gemma",
    "unknown",
    "other",
    "array",
]

for _model, _license in licenses.items():
    if _license not in allowed_licenses:
        licenses[_model] = "other"


def _validation_scheduler_label(model, args) -> str:
    scheduler_name = getattr(model, "VALIDATION_SCHEDULER_NAME", None)
    if scheduler_name is None:
        scheduler_name = (
            "FlowMatchEulerDiscreteScheduler"
            if model.PREDICTION_TYPE.value in ("flow_matching", "flow_map")
            else args.validation_noise_scheduler
        )

    distillation_method = getattr(args, "distillation_method", None)
    distillation_method = getattr(distillation_method, "value", distillation_method)
    inner_distillation_method = getattr(args, "inner_distillation_method", None)
    inner_distillation_method = getattr(inner_distillation_method, "value", inner_distillation_method)
    if distillation_method == "anyflow2":
        return "AnyFlow2EulerScheduler"
    if distillation_method == "anyflow" or (distillation_method == "h3_drift" and inner_distillation_method == "anyflow"):
        return f"AnyFlowValidationScheduler ({scheduler_name})"
    return str(scheduler_name)


def _model_imports(args):
    output = "import torch\n"
    if args.model_family == "flux3_image":
        output += "from simpletuner.helpers.models.flux3_image.pipeline import Flux3ImagePipeline as DiffusionPipeline"
    elif args.model_family == "moss_image":
        output += "from simpletuner.helpers.models.moss_image.pipeline import MOSSImagePipeline as DiffusionPipeline"
    elif args.model_family == "hdit_plus":
        output += "from simpletuner.helpers.models.hdit_plus.pipeline import HDiTPlusPipeline as DiffusionPipeline"
    elif args.model_family == "solstice":
        output += "from simpletuner.helpers.models.solstice.pipeline import SolsticePipeline as DiffusionPipeline"
    else:
        output += "from diffusers import DiffusionPipeline"
    if "lycoris" == args.lora_type.lower() and "lora" in args.model_type:
        output += "\nfrom lycoris import create_lycoris_from_weights"
    model = StateTracker.get_model()
    if model is not None and model.gligen:
        output += "\nfrom simpletuner.helpers.training.grounding.gligen_layers import inject_gligen_layers"

    return f"{output}"


def ema_info(args):
    if args.use_ema:
        ema_information = """
## Exponential Moving Average (EMA)

SimpleTuner generates a safetensors variant of the EMA weights and a pt file.

The safetensors file is intended to be used for inference, and the pt file is for continuing finetuning.

The EMA model may provide a more well-rounded result, but typically will feel undertrained compared to the full model as it is a running decayed average of the model weights.
"""
        return ema_information
    return ""


def lycoris_download_info():
    """output a function to download the adapter"""
    output_fn = """
def download_adapter(repo_id: str):
    import os
    from huggingface_hub import hf_hub_download
    adapter_filename = "pytorch_lora_weights.safetensors"
    cache_dir = os.environ.get('HF_PATH', os.path.expanduser('~/.cache/huggingface/hub/models'))
    cleaned_adapter_path = repo_id.replace("/", "_").replace("\\\\", "_").replace(":", "_")
    path_to_adapter = os.path.join(cache_dir, cleaned_adapter_path)
    path_to_adapter_file = os.path.join(path_to_adapter, adapter_filename)
    os.makedirs(path_to_adapter, exist_ok=True)
    hf_hub_download(
        repo_id=repo_id, filename=adapter_filename, local_dir=path_to_adapter
    )

    return path_to_adapter_file
    """

    return output_fn


def _model_component_name(model):
    model_component_name = f"pipeline.{model.MODEL_TYPE.value}"

    return model_component_name


def _gligen_injection_code(model):
    m = StateTracker.get_model()
    if m is None or not m.gligen:
        return ""
    component = m.get_trained_component(base_model=True)
    model_config = getattr(component, "config", None)
    cross_attention_dim = getattr(model_config, "cross_attention_dim", None)
    if cross_attention_dim is None:
        cross_attention_dim = getattr(model_config, "joint_attention_dim", None)
    if isinstance(cross_attention_dim, (list, tuple)):
        cross_attention_dim = cross_attention_dim[0]
    args = StateTracker.get_args()
    grounding_model = getattr(args, "pretrained_grounding_model_name_or_path", None)
    feature_type = "text-image" if grounding_model else "text-only"
    component_name = _model_component_name(model)
    return (
        f"\n# Inject GLIGEN grounding layers (position_net + fusers) before loading adapter weights"
        f"\ninject_gligen_layers("
        f"\n    model={component_name},"
        f"\n    positive_len={cross_attention_dim},"
        f"\n    cross_attention_dim={cross_attention_dim},"
        f'\n    feature_type="{feature_type}",'
        f"\n)"
    )


def _model_card_base_model(args, base_model: str = None) -> str | None:
    override = getattr(args, "model_card_base_model", None)
    if override:
        validate_repo_id(override)
        return override
    source = (
        base_model or args.pretrained_model_name_or_path or getattr(args, "pretrained_transformer_model_name_or_path", None)
    )
    if not source:
        return None
    unknown_model = f"{args.model_family}/unknown-model"
    if os.path.exists(source):
        return unknown_model
    try:
        validate_repo_id(source)
    except HFValidationError:
        return unknown_model
    return source


def _model_load(args, repo_id: str = None, model=None, base_model: str = None):
    model_component_name = _model_component_name(model)
    hf_user_name = StateTracker.get_hf_username()
    if hf_user_name is not None and repo_id and "/" not in repo_id:
        repo_id = f"{hf_user_name}/{repo_id}" if hf_user_name else repo_id
    gligen_code = _gligen_injection_code(model)
    if "lora" in args.model_type:
        base_model = _model_card_base_model(args, base_model)
        if args.lora_type.lower() == "standard":
            lora_imports = ""
            if args.peft_lora_mode == "singlora":
                # we'll import the SingLoRA setup function
                lora_imports += "from peft_singlora import setup_singlora\n"
                lora_imports += "setup_singlora() # overwrites the nn.Linear mapping in PEFT.\n\n"

            output = (
                f"{lora_imports}"
                f"model_id = '{base_model}'"
                f"\nadapter_id = '{repo_id if repo_id is not None else args.output_dir}'"
                f"\npipeline = DiffusionPipeline.from_pretrained(model_id, torch_dtype={StateTracker.get_weight_dtype()}) # loading directly in bf16"
                f"{gligen_code}"
                f"\npipeline.load_lora_weights(adapter_id)"
            )
        elif args.lora_type.lower() == "lycoris":
            output = (
                f"{lycoris_download_info()}"
                f"\nmodel_id = '{base_model}'"
                f"\nadapter_repo_id = '{repo_id if repo_id is not None else args.output_dir}'"
                f"\nadapter_filename = 'pytorch_lora_weights.safetensors'"
                f"\nadapter_file_path = download_adapter(repo_id=adapter_repo_id)"
                f"\npipeline = DiffusionPipeline.from_pretrained(model_id, torch_dtype={StateTracker.get_weight_dtype()}) # loading directly in bf16"
                f"{gligen_code}"
                "\nlora_scale = 1.0"
            )
    else:
        output = (
            f"model_id = '{repo_id if repo_id else os.path.join(args.output_dir, 'pipeline')}'"
            f"\npipeline = DiffusionPipeline.from_pretrained(model_id, torch_dtype={StateTracker.get_weight_dtype()}) # loading directly in bf16"
            f"{gligen_code}"
        )
    if args.model_type == "lora" and args.lora_type.lower() == "lycoris":
        output += f"\nwrapper, _ = create_lycoris_from_weights(lora_scale, adapter_file_path, {model_component_name})"
        output += "\nwrapper.merge_to()"

    return output


def _torch_device():
    return """'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'"""


def _negative_prompt(args, in_call: bool = False):
    if args.model_family.lower() == "flux":
        return ""
    if not in_call:
        return f"negative_prompt = '{args.validation_negative_prompt}'"
    return "\n    negative_prompt=negative_prompt,"


def _guidance_rescale(model):
    # only these model families support zsnr sampling
    if model.MODEL_TYPE.value != "unet":
        return ""
    return f"\n    guidance_rescale={model.config.validation_guidance_rescale},"


def _skip_layers(args):
    if args.validation_guidance_skip_layers is None:
        return ""
    return f"\n    skip_guidance_layers={args.validation_guidance_skip_layers},"


def _pipeline_move_to(args):
    output = f"pipeline.to({_torch_device()}) # the pipeline is already in its target precision level"

    return output


def _pipeline_quanto(args, model):
    # return some optional lines to run Quanto on the model pipeline
    if args.model_type == "full":
        return ""
    model_component_name = _model_component_name(model)
    comment_character = ""
    was_quantised = "The model was quantised during training, and so it is recommended to do the same during inference time."
    if args.base_model_precision == "no_change":
        comment_character = "#"
        was_quantised = (
            "The model was not quantised during training, so it is not necessary to quantise it during inference time."
        )
    output = f"""
## Optional: quantise the model to save on vram.
## Note: {was_quantised}
{comment_character}from optimum.quanto import quantize, freeze, qint8
{comment_character}quantize({model_component_name}, weights=qint8)
{comment_character}freeze({model_component_name})
    """

    return output


def _validation_resolution(args):
    if args.validation_resolution == "" or args.validation_resolution is None:
        return f"width=1024,\n" f"    height=1024,"
    validation_resolution_str = str(args.validation_resolution)
    resolutions = [validation_resolution_str]
    if "," in validation_resolution_str:
        # split the resolution into a list of resolutions
        resolutions = validation_resolution_str.split(",")
    for resolution in resolutions:
        if "x" in resolution:
            return f"width={resolution.split('x')[0]},\n" f"    height={resolution.split('x')[1]},"
        return f"width={resolution},\n" f"    height={resolution},"


def _output_attribute(args, model):
    if "Video" in str(type(model)):
        return "frames[0]"
    return "images[0]"


def _output_save_call(args):
    if args.model_family in ["ltxvideo", "ltxvideo2", "wan", "wan_s2v", "infinitetalk"]:
        return f"""
from diffusers.utils.export_utils import export_to_gif
export_to_gif(model_output, "output.gif", fps={args.framerate})
"""
    return f"""
model_output.save("output.png", format="PNG")
"""


def code_example(args, repo_id: str = None, model=None, base_model: str = None):
    """Return a string with the code example."""
    if getattr(args, "distillation_method", None) == "anyflow2":
        from simpletuner.helpers.distillation.anyflow2.distiller import basis_settings

        base = _model_card_base_model(args, base_model)
        configured = getattr(args, "distillation_config", None) or {}
        options = configured.get("anyflow2", configured)
        count, shift = basis_settings(options, args.model_family)
        settings = {
            "pretrained_model_name_or_path": base,
            "distillation_method": "anyflow2",
            "distillation_config": {
                "anyflow2": {
                    "num_horizon_basis": count,
                    "shift": shift,
                    "final_step_size_scale": options.get("final_step_size_scale", 0.3),
                }
            },
            "init_lora": "anyflow2-adapter/pytorch_lora_weights.safetensors",
            "init_lora_step": 0,
            "validation_num_inference_steps": 4,
            "validation_guidance": 1.0,
        }
        return (
            "Select the same model family, flavour and base checkpoint in SimpleTuner. "
            "SimpleTuner reads the continuous-horizon head settings from the adapter and installs its interval Euler scheduler.\n\n"
            f"```sh\nhf download {repo_id or 'your-org/your-adapter'} pytorch_lora_weights.safetensors "
            "--local-dir anyflow2-adapter\n```\n\n"
            f"```json\n{json.dumps(settings, indent=2)}\n```"
        )
    # Check if model provides custom code example
    if model and hasattr(model, "custom_model_card_code_example"):
        custom_example = model.custom_model_card_code_example(repo_id)
        if custom_example:
            return custom_example
    code_example = f"""
```python
{_model_imports(args)}

{_model_load(args, repo_id, model=model, base_model=base_model)}

prompt = "{args.validation_prompt if args.validation_prompt else 'An astronaut is riding a horse through the jungles of Thailand.'}"
{_negative_prompt(args)}
{_pipeline_quanto(args, model)}
{_pipeline_move_to(args)}
model_output = pipeline(
    prompt=prompt,{_negative_prompt(args, in_call=True) if args.model_family.lower() != 'flux' else ''}
    num_inference_steps={args.validation_num_inference_steps},
    generator=torch.Generator(device={_torch_device()}).manual_seed({args.validation_seed or args.seed or 42}),
    {_validation_resolution(args)}
    guidance_scale={args.validation_guidance},{_guidance_rescale(model)}{_skip_layers(args)}
).{_output_attribute(args, model)}
{_output_save_call(args)}
```
"""
    return code_example


def model_type(args):
    prefix = ""
    if args.controlnet or args.control:
        prefix += "ControlNet "
    model = StateTracker.get_model()
    if model is not None and model.gligen:
        prefix += "GLIGEN "
    if "lora" in args.model_type:
        if "standard" == args.lora_type.lower():
            if args.peft_lora_mode == "singlora":
                return f"{prefix}PEFT SingLoRA"
            if (
                StateTracker.get_model() is not None
                and StateTracker.get_model().MODEL_TYPE.value == "unet"
                and args.controlnet
            ):
                # SDXL and SD1x use LoHa for ControlNet adapters.
                return f"{prefix}PEFT LoHa"
            return f"{prefix}PEFT LoRA"
        if "lycoris" == args.lora_type.lower():
            return f"{prefix}LyCORIS adapter"
    else:
        return f"{prefix}full rank finetune"


def lora_info(args):
    """Return a string with the LORA information."""
    if "lora" not in args.model_type:
        return ""
    if args.lora_type.lower() == "standard":
        return f"""- LoRA Rank: {args.lora_rank}
- LoRA Alpha: {args.lora_alpha}
- LoRA Dropout: {args.lora_dropout}
- LoRA initialisation style: {args.lora_init_type}
- LoRA mode: {lora_mode_labels.get(args.peft_lora_mode, "Standard LoRA")}
    """
    if args.lora_type.lower() == "lycoris":
        lycoris_config_file = args.lycoris_config
        # read the json file
        with open(lycoris_config_file, "r") as file:
            try:
                lycoris_config = json.load(file)
            except:
                lycoris_config = {"error": "could not locate or load LyCORIS config."}
        return f"""
### LyCORIS Config:\n```json\n{json.dumps(lycoris_config, indent=4)}\n```
"""


def model_card_note(args):
    """Return a string with the model card note."""
    note_contents = args.model_card_note if args.model_card_note else ""
    if note_contents is None or note_contents == "":
        return ""
    return f"\n**Note:** {note_contents}\n"


def _model_card_bool(args, name: str) -> bool:
    value = getattr(args, name, False)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def _model_card_optional_value(args, name: str):
    value = getattr(args, name, None)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return None


def _model_card_training_modes(args, model: Optional[ModelFoundation] = None) -> str:
    lines = []
    model_specific_info = ""
    if model and hasattr(model, "custom_model_card_training_mode_info"):
        model_specific_info = model.custom_model_card_training_mode_info(args) or ""
        if not isinstance(model_specific_info, str):
            model_specific_info = ""
        model_specific_info = model_specific_info.strip()

    if _model_card_bool(args, "nextlat_enabled"):
        lines.append("- NextLat: Enabled")
        lines.append(f"  - Block index: `{_model_card_optional_value(args, 'nextlat_block_index')}`")
        lines.append(f"  - Weight: `{_model_card_optional_value(args, 'nextlat_weight')}`")
        lines.append(f"  - State loss: `{_model_card_optional_value(args, 'nextlat_state_loss')}`")
        lines.append(f"  - KL weight: `{_model_card_optional_value(args, 'nextlat_kl_weight')}`")

    if _model_card_bool(args, "xm_enabled"):
        lines.append("- XM: Enabled")
        lines.append(f"  - Candidate count: `{_model_card_optional_value(args, 'xm_candidate_count')}`")
        lines.append(f"  - Selection scope: `{_model_card_optional_value(args, 'xm_selection_scope')}`")
        lines.append(f"  - Training target: `{_model_card_optional_value(args, 'xm_training_target')}`")
        lines.append(f"  - Block size: `{_model_card_optional_value(args, 'xm_block_size')}`")

    if not lines and not model_specific_info:
        return ""
    blocks = []
    if model_specific_info:
        blocks.append(model_specific_info)
    if lines:
        blocks.append("\n".join(lines))
    return "## Training modes\n\n" + "\n".join(blocks) + "\n\n"


def save_metadata_sample(
    image_path: str,
    image: Union[Image.Image, np.ndarray, list, str, torch.Tensor],
    sample_rate: int = 44100,
    config: Any = None,
):
    if isinstance(image, str):
        import shutil

        file_extension = os.path.splitext(image)[1][1:]  # Get extension without dot
        if os.path.dirname(os.path.abspath(image)) == os.path.dirname(os.path.abspath(image_path)):
            return image, file_extension
        output_path = f"{image_path}.{file_extension}"
        shutil.copy2(image, output_path)
    elif torch.is_tensor(image) or isinstance(image, np.ndarray):
        from simpletuner.helpers.training.validation_audio import _coerce_audio_tensor

        tensor = _coerce_audio_tensor(image)
        if tensor is None:
            raise ValueError(f"Cannot export sample type {type(image)} as audio.")
        audio_np = tensor.numpy().T
        if audio_np.shape[1] == 1:
            audio_np = audio_np.squeeze(1)
        if np.issubdtype(audio_np.dtype, np.floating):
            audio_np = np.clip(audio_np, -1.0, 1.0)
            audio_np = (audio_np * 32767.0).astype(np.int16)
        file_extension = "wav"
        output_path = f"{image_path}.{file_extension}"
        scipy.io.wavfile.write(output_path, sample_rate, audio_np)
    elif isinstance(image, list):
        file_extension = "gif"
        output_path = f"{image_path}.{file_extension}"
        export_to_gif(
            image=image,
            output_gif_path=output_path,
            fps=StateTracker.get_args().framerate,
        )
    elif isinstance(image, Image.Image):
        output_path, file_extension = save_image_with_validation_format(image, image_path, config)
    else:
        raise ValueError(f"Cannot export sample type {type(image)} yet.")

    return output_path, file_extension


def _model_card_family_tag(model_family: str):
    if model_family == "moss_image":
        return "moss-image"
    if model_family in ["ltxvideo", "ltxvideo2"]:
        # the hub has a hyphen.
        return "ltx-video" if model_family == "ltxvideo" else "ltx-2"
    if model_family in ("wan", "wan_s2v"):
        return "WanPipeline"
    if model_family == "infinitetalk":
        return "InfiniteTalkPipeline"
    return model_family


def _pipeline_tag(args):
    audio_model_families = {"ace_step", "heartmula"}
    video_model_families = {
        "hunyuanvideo",
        "longcat_video",
        "ltxvideo",
        "ltxvideo2",
        "minimaxh3",
        "sanavideo",
        "wan",
        "wan_s2v",
        "infinitetalk",
    }
    if args.model_family in audio_model_families:
        return "text-to-audio"
    return "text-to-video" if args.model_family in video_model_families else "text-to-image"


def _secondary_pipeline_tag(args):
    pipeline_tag = _pipeline_tag(args)
    if pipeline_tag == "text-to-video":
        return "image-to-video"
    if pipeline_tag == "text-to-audio":
        return "audio"
    return "image-to-image"


def _license_metadata(model: ModelFoundation) -> str:
    metadata = f"license: {model.MODEL_LICENSE}"
    license_name = getattr(model, "MODEL_LICENSE_NAME", None)
    license_link = getattr(model, "MODEL_LICENSE_LINK", None)
    if isinstance(license_name, str) and license_name:
        metadata += f"\nlicense_name: {json.dumps(license_name)}"
    if isinstance(license_link, str) and license_link:
        metadata += f"\nlicense_link: {json.dumps(license_link)}"
    return metadata


def _format_sample_rate(value: Any) -> Optional[str]:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if numeric <= 0:
        return None
    if numeric >= 1000:
        khz_value = numeric / 1000.0
        khz_str = f"{khz_value:.2f}".rstrip("0").rstrip(".")
        return f"{khz_str} kHz"
    hz_str = f"{numeric:.2f}".rstrip("0").rstrip(".")
    return f"{hz_str} Hz"


def _duration_bucket_sort_key(bucket_key: str) -> tuple:
    if not isinstance(bucket_key, str):
        return (1, str(bucket_key))
    stripped = bucket_key.lower().rstrip("s")
    try:
        numeric = float(stripped)
        return (0, numeric)
    except ValueError:
        return (1, bucket_key)


def _positive_sample_count(value):
    try:
        value = int(value)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _audio_dataset_overview(dataset: DatasetRuntime) -> str:
    config = dataset.config
    options = config.get("audio") or {}
    lines = [f"- Repeats: {config.get('repeats', 0)}"]
    stored_count, stored_rate, stored_channels = dataset.audio_metadata_summary()
    sample_count = dataset.describe().accepted_samples
    lines.append(f"- Total number of audio files: {stored_count if sample_count is None else sample_count}")
    sample_rate = config.get("sample_rate") or config.get("audio_sample_rate") or options.get("sample_rate") or stored_rate
    channels = config.get("num_channels") or config.get("audio_num_channels") or options.get("channels") or stored_channels
    if formatted_rate := _format_sample_rate(sample_rate):
        lines.append(f"- Sample rate: {formatted_rate}")
    if num_channels := _positive_sample_count(channels):
        lines.append(f"- Channels: {num_channels}")
    counts = dataset.rank_bucket_counts()
    if counts:
        ordered = sorted(counts, key=_duration_bucket_sort_key)
        lines.append("- Duration buckets: " + ", ".join(f"{bucket} ({counts[bucket]})" for bucket in ordered))
    _append_dataset_role(lines, dataset)
    return "\n".join(lines) + "\n"


def _append_dataset_role(lines, dataset):
    lines.append(f"- Used for regularisation data: {'Yes' if dataset.is_regularisation_data else 'No'}")
    if conditioning_type := dataset.conditioning_type:
        lines.append(f"- Conditioning type: {conditioning_type}")


def _dataset_overview_for_model(model: ModelFoundation, dataset: DatasetRuntime) -> str:
    config = dataset.config
    dataset_type = ensure_dataset_type(config["dataset_type"])
    if isinstance(model, AudioModelFoundation) and dataset_type is DatasetType.AUDIO:
        return _audio_dataset_overview(dataset)

    description = dataset.describe()
    count = description.accepted_samples
    if dataset.uses_native_schedule:
        lines = [f"- Accepted samples: {count if count is not None else 'unknown'}"]
        if dataset.training_dataloader is not None:
            lines.append(f"- Scheduled batches per rank: {dataset.training_batch_count()}")
        return "\n".join(lines) + "\n"

    bucket_counts = dataset.rank_bucket_counts()
    estimate = False
    if count is None and config.get("type") != "webshart":
        count, estimate = dataset.estimate_accepted_sample_count(bucket_counts)
    cap = _positive_sample_count(config.get("max_num_samples")) or _positive_sample_count(dataset.sample_limit())
    if count is not None and cap is not None:
        estimate = False
        count = min(count, cap)
    media = {DatasetType.IMAGE: "images", DatasetType.VIDEO: "videos", DatasetType.AUDIO: "audio"}[dataset_type]
    count_description = f"~{count}" if estimate else count if count is not None else "unknown"
    lines = [
        f"- Repeats: {config.get('repeats', 0)}",
        f"- Total number of {media}: {count_description}",
        f"- Total number of aspect buckets on this rank: {len(bucket_counts)}",
    ]
    schedule = StateTracker.get_dataset_schedule(dataset.id) or {}
    start_epoch = schedule.get("start_epoch", 1)
    start_step = schedule.get("start_step", 0)
    reached = schedule.get("reached", False)
    if start_epoch > 1 or start_step > 0 or not reached:
        status = "not reached"
        if reached:
            epoch = schedule.get("reached_at_epoch")
            step = schedule.get("reached_at_step")
            status = f"reached at epoch {epoch if epoch is not None else '?'}, step {step if step is not None else '?'}"
        lines.append(f"- Schedule: start_epoch={start_epoch}, start_step={start_step} ({status})")
    if dataset_type is DatasetType.IMAGE:
        resolution_unit = "megapixels" if config.get("resolution_type") == "area" else "px"
        crop = config.get("crop")
        lines.append(f"- Resolution: {config.get('resolution')} {resolution_unit}")
        lines.append(f"- Cropped: {crop}")
        if crop:
            lines.append(f"- Crop style: {config.get('crop_style')}")
            lines.append(f"- Crop aspect: {config.get('crop_aspect')}")
    elif dataset_type is DatasetType.VIDEO:
        video = config.get("video") or {}
        lines.append(f"- Target frame count: {config.get('frames_per_video') or video.get('num_frames') or 'unknown'}")
        lines.append(f"- FPS: {config.get('fps') or video.get('fps') or 'unknown'}")
    else:
        sample_rate = config.get("sample_rate") or config.get("audio_sample_rate") or "unknown"
        lines.append(f"- Sample rate: {sample_rate}")
        lines.append(f"- Target samples: {config.get('sample_size') or config.get('audio_samples') or 'unknown'}")
    _append_dataset_role(lines, dataset)
    return "\n".join(lines) + "\n"


def _normalize_validation_prompts(validation_prompts):
    if validation_prompts is None:
        return None
    normalized_prompts = []
    for idx, entry in enumerate(validation_prompts):
        if isinstance(entry, str):
            normalized_prompts.append(entry)
            continue
        prompt_text = getattr(entry, "prompt", None)
        if prompt_text is None or not isinstance(prompt_text, str):
            raise TypeError(
                f"Validation prompts must be strings or provide a string 'prompt' attribute "
                f"(index {idx}, got {type(entry).__name__})."
            )
        normalized_prompts.append(prompt_text)
    return normalized_prompts


def save_model_card(
    model: ModelFoundation,
    repo_id: str,
    images=None,
    audios=None,
    base_model: str = "",
    train_text_encoder: bool = False,
    prompt: str = "",
    validation_prompts: list = None,
    validation_shortnames: list = None,
    repo_folder: str = None,
    global_step: int = None,
    epoch: int = None,
):
    if repo_folder is None:
        raise ValueError("The repo_folder must be specified and not be None.")
    args = StateTracker.get_args()
    model_family = StateTracker.get_model_family()
    base_model = _model_card_base_model(args, base_model)
    if model_family == "clef2" and args.model_type == "full":
        with open(os.path.join(repo_folder, "README.md"), "w", encoding="utf-8") as card:
            card.write(
                f"""---
license: apache-2.0
tags: [clef2, qwen4, decision-model, simpletuner]
inference: false
---

# Clef-2 decision head

SimpleTuner trained this joint schema head for {global_step} steps with the backbone frozen.
Use the matching base model ({base_model}). Load its release model and replace the head weights.

```python
from safetensors.torch import load_file

model.head.load_state_dict(load_file("joint_head.safetensors"), strict=True)
```
"""
            )
        return
    if model_family in QWEN4_FAMILIES:
        decision = model_family == "clef2"
        title = "Clef-2 backbone" if decision else "Qwen4"
        tags = "clef2, qwen4, decision-model" if decision else "qwen4"
        setup = (
            f"Load the matching Clef-2 release ({base_model}) as `model` and set `base_model = model.language_model`. Keep the released joint head."
            if decision
            else "Load the matching Qwen4 checkpoint as `base_model`."
        )
        if args.lora_type.lower() == "lycoris":
            adapter = "LyCORIS LoKr"
            metadata = f"tags: [{tags}, lycoris, lokr, simpletuner]"
            usage = """Run this from the adapter directory.

```python
import json
from pathlib import Path
from lycoris import create_lycoris_from_weights

config = json.loads(Path("lycoris_config.json").read_text())
network, _ = create_lycoris_from_weights(config["multiplier"], "pytorch_lora_weights.safetensors", base_model)
network.apply_to()
network.to(base_model.get_output_embeddings().weight)
network.eval()
```"""
        else:
            adapter = "LoRA"
            metadata = f"library_name: peft\ntags: [{tags}, lora, simpletuner]"
            usage = (
                "Use `base_model.load_adapter(adapter_directory)` before scoring decisions."
                if decision
                else "Use `PeftModel.from_pretrained(base_model, adapter_directory)`."
            )
        with open(os.path.join(repo_folder, "README.md"), "w", encoding="utf-8") as card:
            card.write(
                f"""---
{metadata}
inference: false
---

# {title} {adapter}

SimpleTuner trained this adapter for {global_step} steps. {setup} {usage}
"""
            )
        return
    validation_prompts = _normalize_validation_prompts(validation_prompts)
    prompts_by_shortname = dict(zip(validation_shortnames or [], validation_prompts or []))
    logger.debug(f"Validating from prompts: {validation_prompts}")
    assets_folder = os.path.join(repo_folder, "assets")
    optimizer_config = StateTracker.get_args().optimizer_config
    if optimizer_config is None:
        optimizer_config = ""
    os.makedirs(assets_folder, exist_ok=True)
    datasets_str = ""
    for dataset in StateTracker.get_datasets(DatasetType.IMAGE, DatasetType.VIDEO, DatasetType.AUDIO).values():
        datasets_str += f"### {dataset.id}\n"
        datasets_str += _dataset_overview_for_model(model, dataset)
    widget_str = ""
    idx = 0
    negative_prompt_text = str(args.validation_negative_prompt)
    if negative_prompt_text == "":
        negative_prompt_text = "''"
    has_video = False
    has_audio = False
    has_media = (images is not None and len(images) > 0) or (audios is not None and len(audios) > 0)
    audio_sample_rate = model.validation_audio_sample_rate() or 44100

    def _add_widget_entries(media, asset_prefix: str):
        nonlocal widget_str, idx, has_video, has_audio
        media_items = media.items() if isinstance(media, dict) else enumerate(media)
        for shortname_idx, (shortname, media_list) in enumerate(media_items):
            if not isinstance(media_list, list):
                media_list = [media_list]
            validation_prompt = "no prompt available"
            if validation_prompts is not None:
                if isinstance(media, dict) and validation_shortnames is not None:
                    validation_prompt = prompts_by_shortname.get(shortname, f"prompt not found ({shortname})")
                elif shortname_idx < len(validation_prompts):
                    validation_prompt = validation_prompts[shortname_idx]
                else:
                    validation_prompt = f"prompt not found ({shortname_idx})"
            if validation_prompt == "":
                validation_prompt = "unconditional (blank prompt)"
            else:
                validation_prompt = validation_prompt.replace("'", "''")
            sub_idx = 0
            for media_sample in media_list:
                output_path, media_extension = save_metadata_sample(
                    image_path=os.path.join(assets_folder, f"{asset_prefix}_{idx}_{sub_idx}"),
                    image=media_sample,
                    sample_rate=audio_sample_rate,
                    config=args,
                )
                asset_filename = os.path.basename(output_path)
                if media_extension in {"mp4", "avi", "mov", "webm"}:
                    has_video = True
                if media_extension in {"wav", "flac", "mp3", "ogg", "m4a"}:
                    has_audio = True
                widget_str += f"\n- text: '{validation_prompt}'"
                widget_str += "\n  parameters:"
                widget_str += f"\n    negative_prompt: '{negative_prompt_text}'"
                widget_str += "\n  output:"
                widget_url = f"./assets/{asset_filename}"
                widget_str += f"\n    url: {widget_url}"
                idx += 1
                sub_idx += 1

    if has_media:
        widget_str = "widget:"
        if images is not None and len(images) > 0:
            _add_widget_entries(images, "image")
        if audios is not None and len(audios) > 0:
            _add_widget_entries(audios, "audio")
    gallery_intro = ""
    if has_media:
        if has_video and has_audio:
            gallery_intro = "You can find some example images, videos, and audio samples in the following gallery:"
        elif has_video:
            gallery_intro = "You can find some example images and videos in the following gallery:"
        elif has_audio and images is not None and len(images) > 0:
            gallery_intro = "You can find some example images and audio samples in the following gallery:"
        elif has_audio:
            gallery_intro = "You can find some example audio samples in the following gallery:"
        else:
            gallery_intro = "You can find some example images in the following gallery:"
    gallery_section = f"{gallery_intro}\n\n<Gallery />\n" if has_media else ""
    validation_disabled = _model_card_bool(args, "validation_disable")
    validation_intro = (
        "Validation was disabled during training."
        if validation_disabled
        else (
            "The main validation prompt used during training was:"
            if prompt
            else (
                "Validation used ground-truth images as an input for partial denoising (img2img)."
                if args.validation_using_datasets
                else "No validation prompt was used during training."
            )
        )
    )
    validation_prompt_block = f"```\n{prompt}\n```\n" if prompt and not validation_disabled else ""
    validation_settings = ""
    if not validation_disabled:
        validation_settings = f"""## Validation settings
- CFG: `{StateTracker.get_args().validation_guidance}`
- CFG Rescale: `{StateTracker.get_args().validation_guidance_rescale}`
- Steps: `{StateTracker.get_args().validation_num_inference_steps}`
- Sampler: `{_validation_scheduler_label(model, StateTracker.get_args())}`
- Seed: `{StateTracker.get_args().validation_seed}`
- Resolution{'s' if ',' in str(StateTracker.get_args().validation_resolution) else ''}: `{str(StateTracker.get_args().validation_resolution)}`
{f"- Skip-layer guidance: {_skip_layers(args)}" if args.model_family in ['sd3', 'flux'] else ''}

Note: The validation settings are not necessarily the same as the [training settings](#training-settings).

"""
    sage_usage = getattr(args.sageattention_usage, "value", args.sageattention_usage)
    license_metadata = _license_metadata(model)
    base_model_metadata = f'base_model: "{base_model}"\n' if base_model else ""
    model_description = (
        f"This is a {model_type(args)} derived from [{base_model}](https://huggingface.co/{base_model})."
        if base_model
        else "This model was trained from scratch."
    )
    text_encoder_source = "base model text encoder" if base_model else "original text encoders"
    yaml_content = f"""---
{license_metadata}
{base_model_metadata}tags:
  - {_model_card_family_tag(model_family)}
  - {f'{_model_card_family_tag(model_family)}-diffusers' if 'deepfloyd' not in args.model_type else 'deepfloyd-if-diffusers'}
  - {_pipeline_tag(args)}
  - {_secondary_pipeline_tag(args)}
  - diffusers
  - simpletuner
  - {'not-for-all-audiences' if not args.model_card_safe_for_work else 'safe-for-work'}
  - {args.model_type}
{'  - controlnet' if args.controlnet or args.control else ''}
{'  - gligen' if StateTracker.get_model() is not None and StateTracker.get_model().gligen else ''}
{'  - template:sd-lora' if 'lora' in args.model_type else ''}
{f'  - {args.lora_type}' if 'lora' in args.model_type else ''}
pipeline_tag: {_pipeline_tag(args)}
inference: true
{widget_str}
---

"""
    model_card_content = f"""# {repo_id}

{model_description}

{validation_intro}
{validation_prompt_block}

{model_card_note(args)}
{validation_settings}{gallery_section}

The text encoder {'**was**' if train_text_encoder else '**was not**'} trained.
{f'You may reuse the {text_encoder_source} for inference.' if not train_text_encoder else 'If the text encoder from this repository is not used at inference time, unexpected or bad results could occur.'}


## Training settings

- Training epochs: {(epoch - 1) if epoch is not None else (StateTracker.get_epoch() - 1)}
- Training steps: {global_step if global_step is not None else StateTracker.get_global_step()}
- Learning rate: {StateTracker.get_args().learning_rate}
  - Learning rate schedule: {StateTracker.get_args().lr_scheduler}
  - Warmup steps: {StateTracker.get_args().lr_warmup_steps}
- Max grad {StateTracker.get_args().grad_clip_method}: {StateTracker.get_args().max_grad_norm}
- Effective batch size: {StateTracker.get_args().train_batch_size * StateTracker.get_args().gradient_accumulation_steps * StateTracker.get_accelerator().num_processes}
  - Micro-batch size: {StateTracker.get_args().train_batch_size}
  - Gradient accumulation steps: {StateTracker.get_args().gradient_accumulation_steps}
  - Number of GPUs: {StateTracker.get_accelerator().num_processes}
- Gradient checkpointing: {StateTracker.get_args().gradient_checkpointing}
- Prediction type: {model.PREDICTION_TYPE.value}{model.custom_model_card_schedule_info()}
{f'- Internal Guidance: block {args.internal_guidance_block_index if args.internal_guidance_block_index is not None else "auto"}, loss weight {args.internal_guidance_loss_weight}, validation scale {args.validation_internal_guidance_scale}' if getattr(args, 'internal_guidance_enabled', False) else ''}
- Optimizer: {StateTracker.get_args().optimizer}{f' (config={optimizer_config})' if optimizer_config not in [None, ''] else ''}
- Trainable parameter precision: {'Pure BF16' if torch.backends.mps.is_available() or StateTracker.get_args().mixed_precision == "bf16" else StateTracker.get_args().mixed_precision}
- Base model precision: `{args.base_model_precision}`
- Caption dropout probability: {(StateTracker.get_args().caption_dropout_probability or 0.0) * 100}%
{'- Xformers: Enabled' if StateTracker.get_args().attention_mechanism == 'xformers' else ''}
{f'- SageAttention: Enabled {sage_usage}' if StateTracker.get_args().attention_mechanism == 'sageattention' else ''}
{('- SLA: Enabled (you MUST use SLA for inference; sla_attention.pt contains attention weights)') if StateTracker.get_args().attention_mechanism == 'sla' else ''}
{lora_info(args=StateTracker.get_args())}

{_model_card_training_modes(args, model=model)}
## Datasets

{datasets_str}

## Inference

{code_example(args=args, repo_id=repo_id, model=model, base_model=base_model)}

{ema_info(args=StateTracker.get_args())}
"""

    logger.debug(f"YAML:\n{yaml_content}")
    logger.debug(f"Model Card:\n{model_card_content}")
    with open(os.path.join(repo_folder, "README.md"), "w", encoding="utf-8") as f:
        f.write(yaml_content + model_card_content)


def save_training_config(repo_folder: str = None, config: dict = None):
    if repo_folder is None:
        raise ValueError("The repo_folder must be specified and not be None.")
    config_path = os.path.join(repo_folder, "simpletuner_config.json")
    serializable_config = make_public_config_serializable(config)
    if isinstance(serializable_config, dict):
        # A worker can receive paths from a different home directory or operating system.
        home = os.path.expanduser("~") + os.sep
        home_path = re.compile(rf"{re.escape(home)}|(?<![\w./-])(?:/(?:home|Users)/|[a-z]:[\\/]+Users[\\/]+)", re.I)
        serializable_config = {key: value for key, value in serializable_config.items() if not home_path.search(str(value))}
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(serializable_config, f, indent=4)
    logger.debug(f"Saved model config to {config_path}")
