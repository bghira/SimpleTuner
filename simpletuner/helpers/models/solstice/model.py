"""Solstice 62M LoRA training and validation integration."""

import json
import os

import torch
import torch.nn.functional as F
from diffusers import FlowMatchEulerDiscreteScheduler
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torchvision import transforms
from transformers import AutoTokenizer, T5GemmaEncoderModel

from simpletuner.helpers.configuration.registry import ConfigRegistry, make_default_rule, make_override_rule
from simpletuner.helpers.models.common import ImageModelFoundation, ModelTypes, PipelineTypes, PredictionTypes
from simpletuner.helpers.models.registry import ModelRegistry
from simpletuner.helpers.models.solstice.pipeline import IMAGE_SIZE, SolsticePipeline
from simpletuner.helpers.models.solstice.text import PROMPT_TEMPLATE, encode_prompts
from simpletuner.helpers.models.solstice.transformer import SolsticeTransformer2DModel
from simpletuner.helpers.training.save_hooks import LORA_SAFETENSORS_FILENAME

RELEASE = "d62-1224"


class T5GemmaTextEncoder(T5GemmaEncoderModel):
    """The encoder half of an encoder-decoder checkpoint."""

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return super().from_pretrained(*args, is_encoder_decoder=False, **kwargs)


def encode_sprite(image):
    """RGBA in [0, 1] to model input: RGB in [-1, 1] and 0 where transparent, binary alpha of -1 or 1."""
    if image.shape != (4, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Solstice is trained on {IMAGE_SIZE}x{IMAGE_SIZE} RGBA images, but received {tuple(image.shape)}.")
    opaque = (image[3:] > 0.5).to(image.dtype)
    return torch.cat([(image[:3] * 2 - 1) * opaque, opaque * 2 - 1])


def pixel_loss_weight(image):
    """Weigh the transparent background's colour down, and both sides of the alpha outline up."""
    opaque = (image[:, 3:4] > 0).float()
    padded = F.pad(opaque, (1, 1, 1, 1))
    outline = (F.max_pool2d(padded, 3, 1) + F.max_pool2d(-padded, 3, 1)).clamp(0, 1)
    color = 0.15 * (1 - opaque) + opaque + 0.5 * outline
    return torch.cat([color.expand(-1, 3, -1, -1), 1 + outline], 1)


class Solstice(ImageModelFoundation):
    NAME = "Solstice"
    MODEL_DESCRIPTION = "Pixel-space flow transformer for 32x32 pixel art sprites"
    PREDICTION_TYPE = PredictionTypes.FLOW_MATCHING
    MODEL_TYPE = ModelTypes.TRANSFORMER
    MODEL_CLASS = SolsticeTransformer2DModel
    MODEL_SUBFOLDER = "transformer"
    PIPELINE_CLASSES = {PipelineTypes.TEXT2IMG: SolsticePipeline}
    AUTOENCODER_CLASS = None
    LOADS_ALPHA_CHANNEL = True
    PIXEL_PREVIEW_INPUTS = {SolsticePipeline: "pred_original_sample"}
    LATENT_CHANNEL_COUNT = 4
    VAE_SCALE_FACTOR = 1
    SUPPORTS_LORA = True
    SUPPORTS_CONTROLNET = False
    USES_DYNAMIC_SHIFT = False
    DEFAULT_LORA_TARGET = [
        "self_attn.qkv",
        "self_attn.proj",
        "cross_attn.q",
        "cross_attn.k",
        "cross_attn.v",
        "cross_attn.proj",
        "mlp.w12",
        "mlp.w3",
    ]
    DEFAULT_MODEL_FLAVOUR = "62m"
    HUGGINGFACE_PATHS = {"62m": "ThalisAI/solstice-62m-pixel-art"}
    TEXT_ENCODER_CONFIGURATION = {
        "text_encoder": {
            "name": "T5Gemma 2B",
            "path": "google/t5gemma-2b-2b-ul2",
            "revision": "main",
            "tokenizer": AutoTokenizer,
            "tokenizer_subfolder": "",
            "use_fast": True,
            "model": T5GemmaTextEncoder,
            "subfolder": "",
        },
    }

    def __init__(self, config, accelerator):
        config.aspect_bucket_alignment = 8
        config.gradient_checkpointing = False
        super().__init__(config, accelerator)
        self.has_vae = False
        self.vae_scale_factor = self.VAE_SCALE_FACTOR

    @classmethod
    def register_config_requirements(cls):
        ConfigRegistry.register_rules(
            "solstice",
            [
                make_override_rule("aspect_bucket_alignment", 8, "Solstice trains on 32px images."),
                make_override_rule("gradient_checkpointing", False, "Solstice is too small to need checkpointing."),
                make_default_rule("flow_schedule_shift", 1.0, "Solstice uses an unshifted flow schedule."),
            ],
        )

    def check_user_config(self):
        super().check_user_config()
        if self.config.model_type != "lora" or self.config.lora_type != "standard":
            raise ValueError("Solstice supports standard LoRA training.")
        if getattr(self.config, "use_dora", False):
            raise ValueError("The Solstice LoRA format has no DoRA weights.")

    def setup_training_noise_schedule(self):
        self.noise_schedule = FlowMatchEulerDiscreteScheduler(shift=self.config.flow_schedule_shift or 1.0)
        return self.config, self.noise_schedule

    def load_model(self, move_to_device=True):
        path = self.config.pretrained_transformer_model_name_or_path or self.config.pretrained_model_name_or_path
        filename = f"pytorch/{RELEASE}/teacher.safetensors"
        if os.path.isdir(path):
            weights = os.path.join(path, filename)
        else:
            weights = hf_hub_download(path, filename, revision=self.config.revision)
        self.model = self.MODEL_CLASS()
        self.model.load_state_dict(load_file(weights))
        self.model.to(
            device=self.accelerator.device if move_to_device else None,
            dtype=self.config.weight_dtype,
        )
        self.post_model_load_setup()

    def get_transforms(self, dataset_type="image"):
        return transforms.Compose([transforms.ToTensor(), encode_sprite])

    def _encode_prompts(self, prompts, is_negative_prompt=False):
        if not self.text_encoders:
            self.load_text_encoder()
        states, mask, pooled = encode_prompts(self.tokenizers[0], self.text_encoders[0], prompts)
        return {"prompt_embeds": states, "attention_masks": mask, "pooled_prompt_embeds": pooled}

    def collate_prompt_embeds(self, text_encoder_output):
        collated = {}
        for key, sample_ndim in (("prompt_embeds", 2), ("attention_masks", 1), ("pooled_prompt_embeds", 1)):
            values = [entry[key] for entry in text_encoder_output]
            collated[key] = torch.cat([value.unsqueeze(0) if value.ndim == sample_ndim else value for value in values])
        return collated

    def convert_text_embed_for_pipeline(self, text_embedding):
        return {
            "prompt_embeds": text_embedding["prompt_embeds"],
            "prompt_attention_mask": text_embedding["attention_masks"],
            "pooled_prompt_embeds": text_embedding["pooled_prompt_embeds"],
        }

    def convert_negative_text_embed_for_pipeline(self, text_embedding):
        return {"negative_" + key: value for key, value in self.convert_text_embed_for_pipeline(text_embedding).items()}

    def model_predict(self, prepared_batch, custom_timesteps=None):
        image = prepared_batch["noisy_latents"]
        sigma = prepared_batch["sigmas"].reshape(image.shape[0])

        def predict(self_condition):
            return self.model(
                image,
                sigma,
                prepared_batch["encoder_hidden_states"],
                prepared_batch["encoder_attention_mask"],
                prepared_batch["added_cond_kwargs"]["text_embeds"],
                self_condition=self_condition,
            ).float()

        self_condition = None
        if self.model.training and torch.is_grad_enabled():
            # Half of the samples also see the model's own estimate of the clean image.
            with torch.no_grad():
                estimate = (image.float() - sigma.float().view(-1, 1, 1, 1) * predict(None)).clamp(-1, 1)
            self_condition = estimate * (torch.rand_like(sigma, dtype=torch.float32) < 0.5).view(-1, 1, 1, 1)
        return {"model_prediction": predict(self_condition)}

    def loss(self, prepared_batch, model_output, apply_conditioning_mask=True):
        # Scaling prediction and target by the square root applies the weight to the squared error.
        scale = pixel_loss_weight(prepared_batch["latents"]).sqrt()
        return super().loss(
            {**prepared_batch, "target": self.get_prediction_target(prepared_batch).float() * scale},
            {**model_output, "model_prediction": model_output["model_prediction"] * scale},
            apply_conditioning_mask,
        )

    def save_lora_weights(self, save_directory, transformer_lora_layers, **kwargs):
        """Save <module>.A and <module>.B tensors, with rank and alpha in the metadata, as Solstice's tools expect."""
        weights = {
            key.replace(".lora_A.weight", ".A").replace(".lora_B.weight", ".B"): value.contiguous()
            for key, value in transformer_lora_layers.items()
        }
        rank, alpha = str(self.lora_config.r), f"{self.lora_config.lora_alpha:g}"
        layers = {"blocks": "all+pix", "layers": "attn+mlp"}
        if self.get_lora_target_layers() != self.DEFAULT_LORA_TARGET:
            layers = {"blocks": "custom", "layers": "custom"}
        metadata = {
            "format": "<module>.A [rank, in], <module>.B [out, rank]; W += strength * alpha / rank * B @ A",
            "base": f"{RELEASE} teacher",
            "rank": rank,
            "alpha": alpha,
            "caption": PROMPT_TEMPLATE.format("<caption>"),
            **layers,
            "ss_base_model_version": f"solstice-{RELEASE}",
            "ss_network_module": "solstice.lora",
            "ss_network_dim": rank,
            "ss_network_alpha": alpha,
            "ss_network_args": json.dumps(layers),
            "modelspec.sai_model_spec": "1.0.0",
            "modelspec.architecture": f"solstice-{RELEASE}/lora",
            "modelspec.implementation": "https://huggingface.co/ThalisAI/solstice-62m-pixel-art",
            "modelspec.title": "Solstice 62M LoRA",
            "modelspec.resolution": f"{IMAGE_SIZE}x{IMAGE_SIZE}",
            "modelspec.prediction_type": "x0",
        }
        os.makedirs(save_directory, exist_ok=True)
        save_file(weights, os.path.join(save_directory, LORA_SAFETENSORS_FILENAME), metadata=metadata)

    def load_lora_weights(self, models, input_dir):
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        model = self.unwrap_model(models.pop())
        state = self._load_init_lora_state_dict(os.path.join(input_dir, LORA_SAFETENSORS_FILENAME))
        state = {key.removeprefix("transformer."): value for key, value in state.items() if not key.endswith(".alpha")}
        if state.keys() != get_peft_model_state_dict(model).keys():
            raise ValueError("The Solstice LoRA checkpoint was trained on other layers than this run.")
        set_peft_model_state_dict(model, state)

    def _load_init_lora_state_dict(self, init_lora_path=None):
        """Read a Solstice LoRA file, whose alpha is only in its metadata, with the names of a Diffusers LoRA."""
        path = init_lora_path or self.config.init_lora
        if not path:
            return None
        state = {}
        with safe_open(path, framework="pt") as weights:
            alpha = float(weights.metadata()["alpha"])
            for key in weights.keys():
                name, _, suffix = key.rpartition(".")
                state[f"transformer.{name}.lora_{suffix}.weight"] = weights.get_tensor(key)
                state[f"transformer.{name}.alpha"] = torch.tensor(alpha)
        return state

    def _load_pipeline(self, pipeline_type=PipelineTypes.TEXT2IMG, load_base_model=True):
        pipeline = SolsticePipeline(
            transformer=self.get_trained_component() if load_base_model else None,
            scheduler=FlowMatchEulerDiscreteScheduler.from_config(self.noise_schedule.config),
            text_encoder=self.text_encoders[0] if self.text_encoders else None,
            tokenizer=self.tokenizers[0] if self.tokenizers else None,
        )
        self.pipelines[pipeline_type] = pipeline
        return pipeline


ModelRegistry.register("solstice", Solstice)
