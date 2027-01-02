"""HDiT+ training and validation integration."""

import math
from functools import cached_property

import torch
from accelerate.utils import DistributedDataParallelKwargs, DistributedType
from diffusers import FlowMatchEulerDiscreteScheduler
from mup import set_base_shapes
from transformers import GemmaTokenizer, SiglipTextModel, T5Tokenizer, UMT5EncoderModel

from simpletuner.helpers.configuration.registry import ConfigRegistry, make_default_rule, make_override_rule
from simpletuner.helpers.data_backend.runtime.context_parallel_sync import get_model_replica_data_info
from simpletuner.helpers.image_manipulation.pixel_grid import PixelAnalysis
from simpletuner.helpers.models.common import ImageModelFoundation, ModelTypes, PipelineTypes, PredictionTypes
from simpletuner.helpers.models.hdit_plus.pipeline import HDiTPlusPipeline
from simpletuner.helpers.models.hdit_plus.pixel_grid import endpoint_grid_loss, pixel_grid_variance
from simpletuner.helpers.models.hdit_plus.router import group_anyflow_intervals, sample_expert_sigmas
from simpletuner.helpers.models.hdit_plus.text import (
    SIGLIP_LENGTH,
    SIGLIP_REPO,
    UMT5_LENGTH,
    UMT5_REPO,
    encode_stream,
    siglip_prompt,
)
from simpletuner.helpers.models.hdit_plus.transformer import HDiTPlusTransformer2DModel
from simpletuner.helpers.models.registry import ModelRegistry
from simpletuner.helpers.training.crepa import SpatialConvProjector
from simpletuner.helpers.training.custom_schedule import apply_flow_schedule_shift

TEXT_FIELDS = ("prompt_embeds", "attention_masks", "prompt_embeds_2", "attention_masks_2")
PIPELINE_FIELDS = ("prompt_embeds", "prompt_attention_mask", "prompt_embeds_2", "prompt_attention_mask_2")


class HDiTPlus(ImageModelFoundation):
    NAME = "HDiT+"
    PROGRESS_LOSS_KEYS = ("hdit_grid_loss",)
    ANYFLOW_ENDPOINT_GRID_WEIGHT = 0.1
    MODEL_DESCRIPTION = "Pixel-space hourglass flow transformer"
    PREDICTION_TYPE = PredictionTypes.FLOW_MATCHING
    MODEL_TYPE = ModelTypes.TRANSFORMER
    MODEL_CLASS = HDiTPlusTransformer2DModel
    MODEL_SUBFOLDER = "transformer"
    PIPELINE_CLASSES = {PipelineTypes.TEXT2IMG: HDiTPlusPipeline, PipelineTypes.IMG2IMG: HDiTPlusPipeline}
    AUTOENCODER_CLASS = None
    SUPPORTS_PARALLEL_PIXEL_PREPARATION = True
    PIXEL_PREVIEW_INPUTS = {HDiTPlusPipeline: "pred_original_sample"}
    LATENT_CHANNEL_COUNT = 3
    VAE_SCALE_FACTOR = 1
    SUPPORTS_LORA = True
    DEFAULT_LORA_TARGET = ["to_q", "to_k", "to_v", "to_out", "mlp_in", "mlp_out"]
    SUPPORTS_CONTROLNET = False
    USES_DYNAMIC_SHIFT = False
    XM_SUPPORTS_SCHEDULED_SAMPLING = True
    XM_SEQUENCE_LIST_KEYS = frozenset({"hdit_conditioning", "intermediate_predictions"})
    TWINFLOW_INTERVAL_CONDITIONING = True
    REGIONAL_COMPILE_REPEATED_BLOCKS = True
    TEACHER_ON_DEVICE_SNAPSHOT = True
    DEFAULT_MODEL_FLAVOUR = "64px-all-blocks"
    HUGGINGFACE_PATHS = {
        "128px": None,
        "128px-edit": None,
        "128px-edit-dca": None,
        "128px-419m": None,
        "256px": None,
        "64px-all-blocks": None,
        "64px": None,
        "64px-proxy": None,
    }
    TEXT_ENCODER_CONFIGURATION = {
        "text_encoder": {
            "name": "SigLIP 2 So400m Long",
            "model": SiglipTextModel,
            "tokenizer": GemmaTokenizer,
            "path": SIGLIP_REPO,
            "revision": "main",
            "tokenizer_subfolder": "",
            "subfolder": "",
        },
        "text_encoder_2": {
            "name": "UMT5 Base",
            "model": UMT5EncoderModel,
            "tokenizer": T5Tokenizer,
            "path": UMT5_REPO,
            "revision": "main",
            "tokenizer_subfolder": "",
            "subfolder": "",
        },
    }

    def __init__(self, config, accelerator):
        config.aspect_bucket_alignment = 8
        if config.model_flavour != "256px":
            config.caption_dropout_probability = 0.0
        super().__init__(config, accelerator)
        self.has_vae = False
        self.vae_scale_factor = self.VAE_SCALE_FACTOR

    @classmethod
    def register_config_requirements(cls):
        ConfigRegistry.register_rules(
            "hdit_plus",
            [
                make_override_rule("aspect_bucket_alignment", 8, "HDiT+ uses 4px patches and one 2×2 merge."),
                make_default_rule("dynamo_use_regional_compilation", True, "Compile repeated HDiT+ blocks."),
            ],
        )

    def check_user_config(self):
        super().check_user_config()
        if not 0 <= getattr(self.config, "hdit_cosmap_probability", 0.0) <= 1:
            raise ValueError("hdit_cosmap_probability must be between 0 and 1.")
        if (loops := getattr(self.config, "hdit_coarse_loops", None)) is not None:
            self.MODEL_CLASS._validate_loops(loops)
        checkpoint = self._checkpoint_config
        if self._expert_routing == "fixed" and not checkpoint.get("expert_sigma_boundaries"):
            raise ValueError("Fixed expert routing requires an HDiT+ checkpoint with sigma boundaries.")
        # Resume can restore a fixed gate from a run initialized with a learned seed.
        resume_moe = checkpoint.get("expert_sigma_boundaries") and getattr(self.config, "resume_from_checkpoint", None)
        if (
            (self._expert_routing == "fixed" or resume_moe)
            and self.accelerator is not None
            and self.accelerator.num_processes > 1
        ):
            if getattr(self.config, "find_unused_parameters", None) is False:
                if self._expert_routing == "fixed":
                    raise ValueError("Fixed HDiT+ routing requires DDP unused-parameter detection.")
            else:
                if self.accelerator.ddp_handler is None:
                    self.accelerator.ddp_handler = DistributedDataParallelKwargs()
                self.accelerator.ddp_handler.find_unused_parameters = True
        if self.config.model_type not in {"full", "lora"} or getattr(self.config, "train_text_encoder", False):
            raise ValueError("HDiT+ requires full or LoRA training with frozen text encoders.")
        if getattr(self.config, "nextlat_enabled", False):
            raise ValueError("NextLat is unsupported for HDiT+ bidirectional image patches.")
        if getattr(self.config, "twinflow_enabled", False) and getattr(self.config, "twinflow_adversarial_enabled", False):
            raise ValueError("HDiT+ supports positive-time TwinFlow only.")
        if getattr(self.config, "crepa_enabled", False) and not getattr(self.config, "irepa_enabled", False):
            raise ValueError("Select iREPA for HDiT+ external representation alignment.")

    def before_accelerator_prepare(self):
        if self.accelerator.distributed_type != DistributedType.MULTI_GPU or self._expert_routing != "fixed":
            return
        # Ranks can run different experts. One bucket per dtype lets each rank
        # finish its local backward before NCCL waits on the other experts.
        model = self.get_trained_component(unwrap_model=False)
        gradient_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
        self.accelerator.ddp_handler.bucket_cap_mb = max(1, math.ceil(gradient_bytes / (1 << 20)))

    @property
    def _expert_config(self):
        return self.get_trained_component().config if getattr(self, "model", None) is not None else self._checkpoint_config

    @property
    def _expert_routing(self):
        return getattr(self.config, "hdit_expert_routing", None) or self._expert_config.get("expert_routing", "learned")

    def sample_default_flow_sigmas(self, batch: dict, state: dict) -> torch.Tensor:
        probability = getattr(self.config, "hdit_cosmap_probability", 0.0)
        cfg = self._expert_config
        if self._expert_routing == "fixed":
            cp, rank, _, _, replicas = get_model_replica_data_info(self.accelerator)
            if not cp:
                rank, replicas = self.accelerator.process_index, self.accelerator.num_processes
            device = self.accelerator.device
            half = torch.tensor(0.5, dtype=torch.float64, device="cpu")
            shifted_half = apply_flow_schedule_shift(self.config, self.noise_schedule, half, batch["noise"])
            return sample_expert_sigmas(
                cfg["expert_sigma_boundaries"],
                batch["latents"].shape[0],
                device=device,
                rank=rank,
                replicas=replicas,
                step=state.get("global_step", 0),
                shift=(shifted_half / (1 - shifted_half)).item(),
                scale=self.config.flow_sigmoid_scale,
                offset=self._get_dataset_timestep_sampling_offset(batch),
                cosmap=probability,
                near_clean=cfg.get("near_clean_probability", 0.0),
            )
        sigmas = super().sample_default_flow_sigmas(batch, state)
        if probability:
            sigmas = self._mix_cosmap(batch, sigmas, probability)
        if extra := cfg.get("near_clean_probability", 0):
            near = torch.rand_like(sigmas) * cfg["expert_sigma_boundaries"][0]
            sigmas = torch.where(torch.rand_like(sigmas) < extra, near, sigmas)
        if self._twinflow_active() and "twinflow_tt" not in batch:
            sigmas, batch["twinflow_tt"] = self._twinflow_intervals(sigmas)
        return sigmas

    @staticmethod
    def _twinflow_intervals(sigmas):
        # Stratify the positive-time RCGM tasks, rotating the remainder for small batches.
        t = sigmas.float()
        mode = (torch.randperm(len(t), device=t.device) + torch.randint(3, (), device=t.device)) % 3
        t = torch.where(mode == 0, 1.0, t)
        span = torch.rand_like(t)
        r = t * (1 - torch.where(mode == 1, 0.05 * span, span))
        return t, torch.where(mode == 0, 0.0, r)

    def group_anyflow_intervals(self, t, r, *, shift, layout, step):
        if self._expert_routing != "fixed":
            return t, r
        return group_anyflow_intervals(
            t, r, self._expert_config["expert_sigma_boundaries"], shift=shift, layout=layout, step=step
        )

    def anyflow_probe_batch(self, batch, start):
        """Pair the positive and negative probes for the non-diffusion rows."""

        def pair(value):
            if torch.is_tensor(value) and value.ndim and value.shape[0] == len(batch["latents"]):
                return torch.cat((value[start:], value[start:]))
            return value

        fields = (
            "latents",
            "noise",
            "sigmas",
            "timesteps",
            "anyflow_t_sigmas",
            self.FLOWMAP_R_TIMESTEP_BATCH_KEY,
            "pixel_size",
            "conditioning_latents",
        )
        probes = {key: pair(batch[key]) for key in fields if key in batch}
        probes["hdit_conditioning"] = tuple(pair(value) for value in batch["hdit_conditioning"])
        return probes

    def _mix_cosmap(self, batch, sigmas, probability):
        # The unshifted CosMap quantile has odds tan(pi * u / 2).
        u = torch.rand_like(sigmas).clamp_min(torch.finfo(sigmas.dtype).eps / 2)
        log_odds = torch.tan(u * (math.pi / 2)).log()
        offset = self.config.flow_sigmoid_scale * self._get_dataset_timestep_sampling_offset(batch)
        cosmap = torch.sigmoid(log_odds + offset)
        cosmap = apply_flow_schedule_shift(self.config, self.noise_schedule, cosmap, batch["noise"])
        return torch.where(torch.rand_like(sigmas) < probability, cosmap, sigmas)

    def setup_training_noise_schedule(self):
        self.noise_schedule = FlowMatchEulerDiscreteScheduler(shift=self.config.flow_schedule_shift or 1.0)
        return self.config, self.noise_schedule

    analyze_pixel_grid = staticmethod(PixelAnalysis.grid)

    @property
    def requires_pixel_size(self):
        return self._checkpoint_config.get("pixel_size") is not None

    def supports_conditioning_dataset(self):
        return self.config.model_flavour in {"128px-edit", "128px-edit-dca"} or self._checkpoint_config.get(
            "reference_conditioning", False
        )

    def requires_conditioning_latents(self):
        # The pixel-space collator returns normalized RGB for strict reference datasets.
        return self.supports_conditioning_dataset()

    def pretrained_load_args(self, pretrained_load_args):
        args = super().pretrained_load_args(pretrained_load_args)
        if self.config.model_flavour in {"128px-edit", "128px-edit-dca"}:
            additions = ["reference_conditioning"]
            if self.config.model_flavour == "128px-edit-dca":
                additions.append("deep_cross_attention")
            for key in additions:
                if not self._checkpoint_config.get(key, False):
                    args[key] = True
                    # Newly added edit parameters need their zero initialization on a real device.
                    args["low_cpu_mem_usage"] = False
        if (routing := getattr(self.config, "hdit_expert_routing", None)) is not None:
            args["expert_routing"] = routing
        if (loops := getattr(self.config, "hdit_coarse_loops", None)) is not None:
            args["coarse_loops"] = loops
        return args

    def load_model(self, move_to_device=True):
        if self.config.pretrained_model_name_or_path or self.config.pretrained_transformer_model_name_or_path:
            return super().load_model(move_to_device=move_to_device)
        width_multiplier = 1 if self.config.model_flavour == "64px-proxy" else 2
        layout = {"width_multiplier": width_multiplier}
        if self.config.model_flavour == "256px":
            layout = dict(width_multiplier=3, local_depth=3, coarse_depth=12, window_size=7)
        elif self.config.model_flavour in {"128px", "128px-edit", "128px-edit-dca"}:
            layout = dict(
                width_multiplier=3,
                base_widths=(128, 256, 256),
                coarse_depth=11,
                window_size=7,
                reference_conditioning=self.supports_conditioning_dataset(),
                deep_cross_attention=self.config.model_flavour == "128px-edit-dca",
            )
        elif self.config.model_flavour == "128px-419m":
            layout = dict(width_multiplier=6, coarse_depth=9)
        if (loops := getattr(self.config, "hdit_coarse_loops", None)) is not None:
            layout["coarse_loops"] = loops
        self.model = self.MODEL_CLASS(**layout, text_attention_interval=None if self._penultimate_text else 4)
        if move_to_device:
            self.model.to(device=self.accelerator.device, dtype=self.config.weight_dtype)
        self.apply_gradient_checkpointing_settings()
        self.post_model_load_setup()

    def post_model_load_setup(self):
        if self._twinflow_active():
            component = self.get_trained_component()
            if component.config.deltatime_type is None:
                component.enable_flowmap_time_conditioning(residual=True)
        super().post_model_load_setup()

    def supports_crepa_self_flow(self):
        return not self._expert_config.get("expert_sigma_boundaries")

    def _prepare_crepa_self_flow_batch(self, batch, state):
        # A coarse token merges four fine patches. All four must share a noise level.
        cell = 2 * self.get_trained_component().config.patch_size
        return self._prepare_image_crepa_self_flow_batch(batch, state, patch_size=cell)

    def _infer_crepa_hidden_size(self):
        return self.get_trained_component().width

    def _init_crepa_regularizer(self):
        super()._init_crepa_regularizer()
        if self.crepa_regularizer is not None:
            crepa = self.crepa_regularizer
            depth = self.get_trained_component().config.coarse_depth
            if not 0 <= int(crepa.block_index) < depth:
                raise ValueError(f"HDiT+ crepa_block_index must select one of the {depth} coarse blocks.")
            if crepa.use_self_flow_features and not 0 <= int(crepa.teacher_block_index) < depth:
                raise ValueError(f"HDiT+ crepa_teacher_block_index must select one of the {depth} coarse blocks.")
            self._set_crepa_mup_shapes()

    def post_quantization_setup(self):
        super().post_quantization_setup()
        if self.crepa_regularizer is not None:
            self._set_crepa_mup_shapes()

    def _set_crepa_mup_shapes(self):
        crepa = self.crepa_regularizer
        with torch.device("meta"):
            base, delta = (
                SpatialConvProjector(
                    width,
                    width if crepa.uses_internal_teacher_features else crepa.encoder_dim,
                    kernel_size=crepa.irepa_projector_kernel_size,
                )
                for width in (256, 512)
            )
        set_base_shapes(crepa.projector, base, delta=delta, rescale_params=False)

    def crepa_encoder_frame_size(self, frame_shape, resolution, patch_size):
        height, width = frame_shape
        scale = resolution / math.sqrt(height * width)
        return tuple(max(1, round(edge * scale / patch_size)) * patch_size for edge in (height, width))

    def decode_latents_to_pixels(self, latents, *, use_tae=False):
        if use_tae:
            raise ValueError("HDiT+ representation alignment takes clean RGB directly.")
        return latents.detach().float().clamp(-1, 1).add(1).mul(0.5).unsqueeze(1)

    @cached_property
    def _checkpoint_config(self):
        transformer_path = getattr(self.config, "pretrained_transformer_model_name_or_path", None)
        path = transformer_path or getattr(self.config, "pretrained_model_name_or_path", None)
        if path:
            subfolder = self.config.pretrained_transformer_subfolder if transformer_path else self.MODEL_SUBFOLDER
            return self.MODEL_CLASS.load_config(
                path, subfolder=None if str(subfolder).lower() == "none" else subfolder, revision=self.config.revision
            )
        return {}

    @cached_property
    def _penultimate_text(self):
        if self._checkpoint_config:
            return self._checkpoint_config["text_attention_interval"] is None
        return self.config.model_flavour in (
            "64px-all-blocks",
            "128px",
            "128px-edit",
            "128px-edit-dca",
            "128px-419m",
            "256px",
        )

    def text_embed_cache_namespace(self):
        return "hdit-plus-penultimate" if self._penultimate_text else super().text_embed_cache_namespace()

    def text_embed_cache_context_key(self, metadata, *, prompt=None):
        if prompt and siglip_prompt(prompt) != prompt:
            return "siglip-high-level-description-umt5-json-v2"
        return super().text_embed_cache_context_key(metadata, prompt=prompt)

    def _encode_prompts(self, prompts, is_negative_prompt=False):
        if not self.text_encoders:
            self.load_text_encoder()
        siglip, siglip_mask = encode_stream(
            self.tokenizers[0],
            self.text_encoders[0],
            [siglip_prompt(prompt) for prompt in prompts],
            SIGLIP_LENGTH,
            penultimate=self._penultimate_text,
        )
        umt5, umt5_mask = encode_stream(
            self.tokenizers[1],
            self.text_encoders[1],
            prompts,
            UMT5_LENGTH,
            penultimate=self._penultimate_text,
            fit_json=True,
        )
        return dict(zip(TEXT_FIELDS, (siglip, siglip_mask, umt5, umt5_mask), strict=True))

    def collate_prompt_embeds(self, text_encoder_output):
        if not text_encoder_output:
            return {}
        collated = {}
        for key in TEXT_FIELDS:
            values = [entry[key] for entry in text_encoder_output]
            sample_ndim = 2 if "embeds" in key else 1
            values = [value.unsqueeze(0) if value.ndim == sample_ndim else value for value in values]
            collated[key] = torch.cat(values, dim=0)
        return collated

    def convert_text_embed_for_pipeline(self, text_embedding):
        return {
            key: text_embedding[source].unsqueeze(0) if text_embedding[source].ndim == ndim else text_embedding[source]
            for key, source, ndim in zip(PIPELINE_FIELDS, TEXT_FIELDS, (2, 1, 2, 1), strict=True)
        }

    def convert_negative_text_embed_for_pipeline(self, text_embedding):
        return {"negative_" + key: value for key, value in self.convert_text_embed_for_pipeline(text_embedding).items()}

    def prepare_batch_conditions(self, batch, state):
        batch = super().prepare_batch_conditions(batch, state)
        text = batch["text_encoder_output"]
        siglip, siglip_mask, umt5, umt5_mask = (text[key] for key in TEXT_FIELDS)
        if (
            self.get_trained_component(unwrap_model=False).training
            and not state.get("is_eval", False)
            and getattr(self.config, "distillation_method", None) != "anyflow2"
        ):
            draw = torch.rand(siglip.shape[0], 1, device=self.accelerator.device)
            if self.config.model_flavour == "256px":
                # Whole-caption dropout already supplied empty masks during collation.
                keep_siglip, keep_umt5 = draw < 0.9, (draw < 0.8) | (draw >= 0.9)
            else:
                keep_siglip, keep_umt5 = draw < 0.8, (draw < 0.7) | ((draw >= 0.8) & (draw < 0.9))
            siglip_mask = siglip_mask.to(draw.device) & keep_siglip
            umt5_mask = umt5_mask.to(draw.device) & keep_umt5
        if self.requires_pixel_size:
            batch["pixel_size"] = batch["pixel_size"].to(self.accelerator.device)
        batch["hdit_conditioning"] = siglip, siglip_mask, umt5, umt5_mask
        return batch

    def get_prediction_target(self, prepared_batch):
        if prepared_batch.get("target") is not None:
            return super().get_prediction_target(prepared_batch)
        return self._twinflow_velocity_target(prepared_batch)

    def _twinflow_velocity_target(self, prepared_batch):
        # Match the RGB head's velocity denominator near clean images.
        return self.MODEL_CLASS.velocity(
            prepared_batch["noisy_latents"], prepared_batch["latents"], prepared_batch["sigmas"]
        )

    def _twinflow_cfg_batches(self, prepared_batch):
        # An empty pair of streams selects the same null token as full caption dropout.
        return [prepared_batch, dict(prepared_batch, hdit_conditioning=(None,) * 4)]

    def _crepa_capture_layers(self, crepa):
        if getattr(self.config, "distillation_method", None):
            return None
        taps = {crepa.block_index}
        if (crepa.use_backbone_features or crepa.use_self_flow_features) and crepa.teacher_block_index is not None:
            taps.add(crepa.teacher_block_index)
        return taps

    def model_predict(self, prepared_batch):
        if self._xm_noise_candidates_enabled(prepared_batch) and self.model.training:
            self._prepare_xm_noise_candidates(prepared_batch)
        image = prepared_batch["noisy_latents"]
        sigma = prepared_batch["sigmas"]
        spatial = sigma.numel() != image.shape[0]
        if not spatial:
            sigma = sigma.reshape(image.shape[0])
        teacher_layer = prepared_batch.get("crepa_capture_block_index")
        states = self._new_hidden_state_buffer() if teacher_layer is None else None
        supervise = self.model.training and torch.is_grad_enabled()
        if getattr(self.config, "distillation_method", None) == "anyflow2":
            # AnyFlow 2 supervises the rollout transition in its own objective.
            supervise = False
        router_kwargs = {}
        model_cfg = self.get_trained_component().config if supervise else None
        if (
            getattr(model_cfg, "expert_sigma_boundaries", None)
            and getattr(model_cfg, "expert_routing", "learned") == "learned"
        ):
            router_kwargs["routing_target"] = prepared_batch["latents"]
        conditioning = prepared_batch["hdit_conditioning"]
        if prepared_batch.get("is_unconditional_pass"):
            text = prepared_batch["text_encoder_output"]
            conditioning = tuple(text[key] for key in TEXT_FIELDS)
        if "twinflow_tt" in prepared_batch:
            router_kwargs["r_timestep"] = prepared_batch["twinflow_tt"].reshape(len(image)).float()
        elif self.FLOWMAP_R_TIMESTEP_BATCH_KEY in prepared_batch:
            # HDiT+ consumes normalized sigmas, whereas the trainer stores scheduler timesteps.
            router_kwargs["r_timestep"] = prepared_batch[self.FLOWMAP_R_TIMESTEP_BATCH_KEY].float() / 1000
            component = self.get_trained_component()
            if component.config.expert_routing == "fixed" and "anyflow_t_sigmas" in prepared_batch:
                # Differentiate the selected expert, even when t ± epsilon straddles a boundary.
                router_kwargs["expert_ids"] = component.router.fixed_ids(prepared_batch["anyflow_t_sigmas"])
        pixel_size = prepared_batch.get("pixel_size")
        if pixel_size is None:
            pixel_size = getattr(model_cfg, "pixel_size", None)
        if teacher_layer is not None:
            router_kwargs["return_coarse_layer"] = teacher_layer
        clean = self.model(
            image,
            sigma,
            *conditioning,
            hidden_states_buffer=states,
            reference=prepared_batch.get("conditioning_latents"),
            pixel_size=pixel_size,
            return_loop_predictions=supervise,
            **router_kwargs,
        )
        if teacher_layer is not None:
            return {"crepa_hidden_states": clean}
        if "routing_target" in router_kwargs:
            clean, router_loss = clean
        output = {
            "model_prediction": self.MODEL_CLASS.velocity(image, clean[-1] if supervise else clean, sigma),
            "hidden_states_buffer": states,
        }
        if supervise and pixel_size is not None:
            # Keep one value per noise draw so XM gathers only the winning penalty.
            if spatial:
                output["hdit_spatial_grid_loss"] = pixel_grid_variance(
                    clean, pixel_size, velocity_scale=self.MODEL_CLASS.velocity_scale(sigma)
                )
            else:
                output["hdit_grid_variance"] = pixel_grid_variance(clean, pixel_size)
            if "anyflow_r_sigmas" in prepared_batch:
                penalty, totals = endpoint_grid_loss(
                    image, output["model_prediction"], sigma, prepared_batch["anyflow_r_sigmas"], pixel_size
                )
                output["anyflow_auxiliary_loss"] = self.ANYFLOW_ENDPOINT_GRID_WEIGHT * penalty
                output["hdit_endpoint_grid_totals"] = totals
        if "routing_target" in router_kwargs:
            output["hdit_router_loss"] = router_loss
        if supervise and len(clean) > 1:
            output["intermediate_predictions"] = tuple(self.MODEL_CLASS.velocity(image, pred, sigma) for pred in clean[:-1])
        if "xm_candidate_count" in prepared_batch:
            output["xm_candidate_count"] = prepared_batch["xm_candidate_count"]
        return output

    def loss_with_logs(self, prepared_batch, model_output, apply_conditioning_mask=True):
        interval = self._twinflow_active()
        if interval:
            prediction, t, velocity, target = self._twinflow_targets(
                prepared_batch, model_output["model_prediction"], self._twinflow_settings()
            )
            # Long jumps predict an interval average. Regressing that output
            # to an instantaneous velocity as well gives contradictory gradients.
            duration = t - prepared_batch["twinflow_tt"]
            weight = 1 + torch.tan((1 - duration) * (math.pi / 2.5))

            def interval_loss(pred):
                return ((pred.float() - target).square() * weight).mean()

            loss = interval_loss(prediction)
            logs = {
                "twinflow_base": loss.detach(),
                "twinflow_realvel": (prediction.detach().float() - velocity).square().mean(),
            }
        else:
            loss, logs = super().loss_with_logs(prepared_batch, model_output, apply_conditioning_mask)
        grid = model_output.get("hdit_spatial_grid_loss")
        if "hdit_grid_variance" in model_output:
            scale = self.MODEL_CLASS.velocity_scale(prepared_batch["sigmas"]).flatten()
            grid = model_output["hdit_grid_variance"] / scale.square()
        if grid is not None:
            grid_loss = grid.mean()
            loss = loss + grid_loss
            logs = {**(logs or {}), "hdit_grid_loss": grid_loss.detach()}
        if "hdit_endpoint_grid_totals" in model_output:
            logs["progress_loss_totals"] = model_output["hdit_endpoint_grid_totals"]
        if "hdit_router_loss" in model_output:
            router_loss = model_output["hdit_router_loss"]
            loss = loss + 0.01 * router_loss
            logs = {**(logs or {}), "hdit_router_loss": router_loss.detach()}
        # XM has selected the final prediction's winning noise draw for every exit.
        if intermediate := model_output.get("intermediate_predictions"):
            # Only the final exit has a matching clean reference for ReflexFlow.
            exit_batch = dict(prepared_batch, _reflexflow_mask=None)
            losses = [
                (
                    interval_loss(prediction)
                    if interval
                    else self.loss(exit_batch, {"model_prediction": prediction}, apply_conditioning_mask)
                )
                for prediction in intermediate
            ]
            early_loss = torch.stack(losses).mean()
            loss = loss + early_loss
            logs = {**(logs or {}), "hdit_intermediate_loss": early_loss.detach()}
        return loss, logs

    def auxiliary_loss(self, model_output, prepared_batch, loss, **kwargs):
        loss, logs = super().auxiliary_loss(model_output, prepared_batch, loss, **kwargs)
        if self.crepa_regularizer is not None and (
            self.crepa_regularizer.base_weight == 0 or (logs or {}).get("crepa_cutoff")
        ):
            # DDP still reduces the projector when its loss weight is zero.
            for parameter in self.crepa_regularizer.projector.parameters():
                loss = loss + parameter.flatten()[0] * 0
        return loss, logs

    def _load_pipeline(self, pipeline_type=PipelineTypes.TEXT2IMG, load_base_model=True):
        if pipeline_type not in self.PIPELINE_CLASSES:
            raise ValueError(f"Unsupported HDiT+ pipeline type: {pipeline_type}")
        transformer = self.get_trained_component() if load_base_model else None
        text_encoders = self.text_encoders or (None, None)
        tokenizers = self.tokenizers or (None, None)
        pipeline = HDiTPlusPipeline(
            transformer=transformer,
            scheduler=FlowMatchEulerDiscreteScheduler.from_config(self.noise_schedule.config),
            text_encoder=text_encoders[0],
            tokenizer=tokenizers[0],
            text_encoder_2=text_encoders[1],
            tokenizer_2=tokenizers[1],
        )
        self.pipelines[pipeline_type] = pipeline
        return pipeline


ModelRegistry.register("hdit_plus", HDiTPlus)
