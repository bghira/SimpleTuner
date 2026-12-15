import logging
import os
from typing import Optional

import torch
from diffusers import DPMSolverMultistepScheduler, FlowMatchEulerDiscreteScheduler
from diffusers.models import AutoencoderKLWan
from diffusers.training_utils import compute_loss_weighting_for_sd3
from transformers import Gemma2Model, GemmaTokenizerFast

from simpletuner.helpers.acceleration import (
    AccelerationBackend,
    AccelerationPreset,
    get_bitsandbytes_presets,
    get_deepspeed_presets,
    get_quanto_presets,
    get_sdnq_presets,
    get_torchao_presets,
)
from simpletuner.helpers.models.common import (
    ModelTypes,
    PipelineTypes,
    PredictionTypes,
    VideoModelFoundation,
    get_model_config_path,
)
from simpletuner.helpers.models.sanavideo.pipeline import SanaVideoPipeline
from simpletuner.helpers.models.sanavideo.transformer import SanaVideoTransformer3DModel
from simpletuner.helpers.scheduled_sampling.reflexflow import apply_reflexflow
from simpletuner.helpers.training.flow_match import fix_flow_match_euler_schedule_bounds
from simpletuner.helpers.training.multi_process import should_log

logger = logging.getLogger(__name__)

if should_log():
    logger.setLevel(os.environ.get("SIMPLETUNER_LOG_LEVEL", "INFO"))
else:
    logger.setLevel("ERROR")


class SanaVideo(VideoModelFoundation):
    SUPPORTS_MUON_CLIP = True
    NAME = "SanaVideo"
    MODEL_DESCRIPTION = "Sana Video generation model"
    ENABLED_IN_WIZARD = True
    PREDICTION_TYPE = PredictionTypes.FLOW_MATCHING
    MODEL_TYPE = ModelTypes.TRANSFORMER
    ATTENTION_KWARG_NAME = "attention_kwargs"
    AUTOENCODER_CLASS = AutoencoderKLWan
    LATENT_CHANNEL_COUNT = 16

    DEFAULT_NOISE_SCHEDULER = "flow_matching"

    # The safe diffusers default value for LoRA training targets.
    DEFAULT_LORA_TARGET = ["to_k", "to_q", "to_v", "to_out.0"]
    # Only training the Attention blocks by default.
    DEFAULT_LYCORIS_TARGET = ["Attention"]

    MODEL_CLASS = SanaVideoTransformer3DModel
    MODEL_SUBFOLDER = "transformer"
    PIPELINE_CLASSES = {
        PipelineTypes.TEXT2IMG: SanaVideoPipeline,
    }

    # The default model flavor to use when none is specified.
    DEFAULT_MODEL_FLAVOUR = "2b-480p"
    HUGGINGFACE_PATHS = {
        "2b-480p": "Efficient-Large-Model/SANA-Video_2B_480p_diffusers",
    }
    MODEL_LICENSE = "apache-2.0"

    TEXT_ENCODER_CONFIGURATION = {
        "text_encoder": {
            "name": "Gemma 2",
            "tokenizer": GemmaTokenizerFast,
            "subfolder": "text_encoder",
            "tokenizer_subfolder": "tokenizer",
            "model": Gemma2Model,
        },
    }

    def requires_special_scheduler_setup(self) -> bool:
        return True

    def _load_scheduler_for_pipeline(self, pipeline_type: str):
        return DPMSolverMultistepScheduler.from_pretrained(
            self._model_config_path(),
            subfolder="scheduler",
            revision=self.config.revision,
            local_files_only=getattr(self.config, "local_files_only", False),
        )

    @classmethod
    def adjust_video_frames(cls, num_frames: int) -> int:
        """Adjust frame count to satisfy frames % 8 == 1 constraint."""
        if num_frames % 8 == 1:
            return num_frames
        # Round down to nearest valid count
        adjusted = ((num_frames - 1) // 8) * 8 + 1
        return max(adjusted, 1)

    @classmethod
    def max_swappable_blocks(cls, config=None) -> Optional[int]:
        # SanaVideo has 20 transformer blocks
        # Leave at least 1 block on GPU
        return 19

    def supports_crepa_self_flow(self) -> bool:
        return True

    def _prepare_crepa_self_flow_batch(self, batch: dict, state: dict) -> dict:
        return self._prepare_video_crepa_self_flow_batch(batch=batch, state=state)

    @classmethod
    def get_acceleration_presets(cls) -> list[AccelerationPreset]:
        # Common settings for memory optimization presets
        _base_memory_config = {
            "base_model_precision": "no_change",
            "gradient_checkpointing": True,
        }

        return [
            # Basic tab - RamTorch options
            AccelerationPreset(
                backend=AccelerationBackend.RAMTORCH,
                level="basic",
                name="RamTorch - Basic",
                description="Streams first 10 of 20 transformer block weights from CPU RAM.",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~30%",
                tradeoff_speed="Increases training time by ~20%",
                tradeoff_notes="Requires 64GB+ system RAM.",
                requires_min_system_ram_gb=64,
                config={
                    **_base_memory_config,
                    "ramtorch": True,
                    "ramtorch_target_modules": "transformer_blocks.0.*,transformer_blocks.1.*,transformer_blocks.2.*,transformer_blocks.3.*,transformer_blocks.4.*,transformer_blocks.5.*,transformer_blocks.6.*,transformer_blocks.7.*,transformer_blocks.8.*,transformer_blocks.9.*",
                },
            ),
            AccelerationPreset(
                backend=AccelerationBackend.RAMTORCH,
                level="aggressive",
                name="RamTorch - Aggressive",
                description="Streams all transformer block weights from CPU RAM.",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~60%",
                tradeoff_speed="Increases training time by ~50%",
                tradeoff_notes="Requires 64GB+ system RAM.",
                requires_min_system_ram_gb=64,
                config={
                    **_base_memory_config,
                    "ramtorch": True,
                    "ramtorch_target_modules": "transformer_blocks.*",
                },
            ),
            # Basic tab - Block swap options
            AccelerationPreset(
                backend=AccelerationBackend.MUSUBI_BLOCK_SWAP,
                level="light",
                name="Block Swap - Light",
                description="Swaps 5 of 20 blocks (~25%).",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~20%",
                tradeoff_speed="Increases training time by ~15%",
                tradeoff_notes="Requires 64GB+ system RAM.",
                requires_min_system_ram_gb=64,
                config={**_base_memory_config, "musubi_blocks_to_swap": 5},
            ),
            AccelerationPreset(
                backend=AccelerationBackend.MUSUBI_BLOCK_SWAP,
                level="balanced",
                name="Block Swap - Balanced",
                description="Swaps 10 of 20 blocks (~50%).",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~45%",
                tradeoff_speed="Increases training time by ~30%",
                tradeoff_notes="Requires 64GB+ system RAM.",
                requires_min_system_ram_gb=64,
                config={**_base_memory_config, "musubi_blocks_to_swap": 10},
            ),
            AccelerationPreset(
                backend=AccelerationBackend.MUSUBI_BLOCK_SWAP,
                level="aggressive",
                name="Block Swap - Aggressive",
                description="Swaps 15 of 20 blocks (~75%).",
                tab="basic",
                tradeoff_vram="Reduces VRAM by ~65%",
                tradeoff_speed="Increases training time by ~55%",
                tradeoff_notes="Requires 64GB+ system RAM.",
                requires_min_system_ram_gb=64,
                config={**_base_memory_config, "musubi_blocks_to_swap": 15},
            ),
            # DeepSpeed presets (multi-GPU only)
            *get_deepspeed_presets(_base_memory_config),
            # SDNQ presets (works on AMD, Apple, NVIDIA)
            *get_sdnq_presets(_base_memory_config),
            # TorchAO presets (NVIDIA only)
            *get_torchao_presets(_base_memory_config),
            # Quanto presets (works on AMD, Apple, NVIDIA)
            *get_quanto_presets(_base_memory_config),
            # BitsAndBytes presets (NVIDIA only)
            *get_bitsandbytes_presets(_base_memory_config),
        ]

    COMPLEX_HUMAN_INSTRUCTION = [
        "Given a user prompt, generate an 'Enhanced prompt' that provides detailed visual descriptions suitable for video generation. Evaluate the level of detail in the user prompt:",
        "- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, motion, and temporal relationships to create vivid and dynamic scenes.",
        "- If the prompt is already detailed, refine and enhance the existing details slightly without overcomplicating.",
        "Here are examples of how to transform or refine prompts:",
        "- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat slowly settling into a curled position, peacefully falling asleep on a warm sunny windowsill, with gentle sunlight filtering through surrounding pots of blooming red flowers.",
        "- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring glowing street lamps gradually lighting up, a diverse crowd of people in colorful clothing walking past, and a double-decker bus smoothly passing by towering glass skyscrapers.",
        "Please generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:",
        "User Prompt: ",
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.LATENT_CHANNEL_COUNT = 16
        self._transformer_model_path = None

    def update_pipeline_call_kwargs(self, pipeline_kwargs):
        """
        When we're running the pipeline, we'll update the kwargs specifically for this model here.
        """
        pipeline_kwargs["frames"] = min(81, self.config.validation_num_video_frames or 81)
        return pipeline_kwargs

    def _format_text_embedding(self, text_embedding: dict):
        """
        Models can optionally format the stored text embedding, eg. in a dict, or
        filter certain outputs from appearing in the file cache.
        """
        # Sana pipeline returns: prompt_embeds, prompt_attention_mask, negative_prompt_embeds, negative_prompt_attention_mask
        # We want to store them.
        prompt_embeds, prompt_attention_mask, negative_prompt_embeds, negative_prompt_attention_mask = text_embedding

        return {
            "prompt_embeds": prompt_embeds,
            "prompt_attention_mask": prompt_attention_mask,
            "negative_prompt_embeds": negative_prompt_embeds,
            "negative_prompt_attention_mask": negative_prompt_attention_mask,
        }

    def convert_text_embed_for_pipeline(self, text_embedding: dict, pipeline_type=None) -> dict:
        return {
            "prompt_embeds": text_embedding["prompt_embeds"],
            "prompt_attention_mask": text_embedding["prompt_attention_mask"],
            "negative_prompt_embeds": text_embedding.get("negative_prompt_embeds"),
            "negative_prompt_attention_mask": text_embedding.get("negative_prompt_attention_mask"),
        }

    def convert_negative_text_embed_for_pipeline(self, text_embedding: dict) -> dict:
        """
        Prepare cached negative prompt embeddings for pipeline execution.
        Falls back to the stored prompt embedding if the cache omits explicit negative entries.
        """
        negative_embeds = text_embedding.get("negative_prompt_embeds") or text_embedding.get("prompt_embeds")
        negative_attention_mask = (
            text_embedding.get("negative_prompt_attention_mask")
            or text_embedding.get("prompt_attention_mask")
            or text_embedding.get("attention_mask")
        )

        if negative_embeds is None:
            raise ValueError("Negative prompt embeddings are missing for SanaVideo.")

        # Add batch dimension if it was stripped during caching.
        if negative_embeds.dim() == 2:
            negative_embeds = negative_embeds.unsqueeze(0)
        if negative_attention_mask is not None and negative_attention_mask.dim() == 1:
            negative_attention_mask = negative_attention_mask.unsqueeze(0)

        return {
            "negative_prompt_embeds": negative_embeds,
            "negative_prompt_attention_mask": negative_attention_mask,
        }

    def _encode_prompts(self, prompts: list, is_negative_prompt: bool = False):
        """
        Encode a prompt.
        """
        # Handle Motion Score
        motion_score = getattr(self.config, "sana_motion_score", None)
        if motion_score is not None and not is_negative_prompt:
            # Append motion score to each prompt
            prompts = [f"{p} motion score: {motion_score}." for p in prompts]
            logger.debug(f"Appended motion score {motion_score} to prompts.")

        # Handle Complex Human Instruction (CHI)
        use_chi = getattr(self.config, "sana_complex_human_instruction", True)
        chi_prompt = self.COMPLEX_HUMAN_INSTRUCTION if use_chi else None

        if is_negative_prompt:
            chi_prompt = None

        pipeline = self.pipelines.get(PipelineTypes.TEXT2IMG)
        if pipeline is None:
            pipeline = self.get_pipeline(PipelineTypes.TEXT2IMG, load_base_model=False)
        return pipeline.encode_prompt(
            prompt=prompts,
            device=self.accelerator.device,
            do_classifier_free_guidance=False,  # We just want embeddings for now
            complex_human_instruction=chi_prompt,
        )

    def model_predict(self, prepared_batch):
        noisy_latents = prepared_batch["noisy_latents"]
        encoder_hidden_states = prepared_batch["encoder_hidden_states"]
        encoder_attention_mask = prepared_batch["encoder_attention_mask"]
        timesteps = prepared_batch["timesteps"]

        # noisy_latents shape: [B, C, F, H, W]
        # encoder_hidden_states: [B, Seq, Dim]

        hidden_states_buffer = self._new_hidden_state_buffer()
        capture_hidden = bool(getattr(self, "crepa_regularizer", None) and self.crepa_regularizer.wants_hidden_states())
        transformer_kwargs = {
            "encoder_hidden_states": encoder_hidden_states,
            "encoder_attention_mask": encoder_attention_mask,
            "timestep": timesteps,
            "timestep_sign": prepared_batch.get("twinflow_time_sign"),
            "return_dict": False,
        }
        if capture_hidden:
            transformer_kwargs["output_hidden_states"] = True
            transformer_kwargs["hidden_state_layer"] = prepared_batch.get(
                "crepa_capture_block_index",
                self.crepa_regularizer.block_index,
            )
        if hidden_states_buffer is not None:
            transformer_kwargs["hidden_states_buffer"] = hidden_states_buffer

        grounding_kwargs = self._build_grounding_position_net_kwargs(prepared_batch.get("grounding_batch"))
        if grounding_kwargs is not None:
            transformer_kwargs["grounding_kwargs"] = grounding_kwargs
        self._apply_flowmap_r_timestep_kwargs(transformer_kwargs, prepared_batch)

        model_output = self.model(
            noisy_latents,
            **transformer_kwargs,
        )
        if capture_hidden:
            if isinstance(model_output, tuple) and len(model_output) >= 2:
                model_pred, crepa_hidden = model_output[0], model_output[1]
            else:
                model_pred = model_output[0] if isinstance(model_output, tuple) else model_output
                crepa_hidden = None
            if crepa_hidden is None and not getattr(self.crepa_regularizer, "use_backbone_features", False):
                raise ValueError(
                    f"CREPA requested hidden states from layer {self.crepa_regularizer.block_index} "
                    "but none were returned. Check that crepa_block_index is within the model's block count."
                )
        else:
            model_pred = model_output[0] if isinstance(model_output, tuple) else model_output
            crepa_hidden = None

        return {
            "model_prediction": model_pred,
            "crepa_hidden_states": crepa_hidden,
            "hidden_states_buffer": hidden_states_buffer,
        }

    def pretrained_load_args(self, pretrained_load_args: dict) -> dict:
        """
        Sanavideo checkpoints occasionally store scale_shift_table with an extra leading dim (1, 2, dim),
        which trips strict size checks. Allow the load to proceed and fix the weight afterwards.
        """
        args = super().pretrained_load_args(pretrained_load_args)
        args["ignore_mismatched_sizes"] = True
        args["low_cpu_mem_usage"] = False  # allow state_dict surgery after load
        return args

    def load_model(self, move_to_device: bool = True):
        # Remember the path/subfolder so we can fetch raw weights if a mismatch is detected.
        self._transformer_model_path = (
            self.config.pretrained_transformer_model_name_or_path or self.config.pretrained_model_name_or_path
        )
        super().load_model(move_to_device)
        self._patch_scale_shift_table_shape()

    def _patch_scale_shift_table_shape(self):
        """Fix scale_shift_table weights saved with an extra leading dimension (1, 2, dim)."""
        if not hasattr(self, "model") or self.model is None:
            return
        param = getattr(self.model, "scale_shift_table", None)
        if param is None or not hasattr(param, "data"):
            return

        expected_shape = tuple(param.shape)
        if len(expected_shape) != 2:
            return

        try:
            tensor = self._load_transformer_weight("scale_shift_table")
        except Exception as exc:
            logger.debug("Could not inspect transformer weights for scale_shift_table: %s", exc)
            return

        if tensor is None:
            return

        if tensor.shape == expected_shape:
            return

        if tensor.shape[0] == 1 and tensor.shape[1:] == expected_shape:
            squeezed = tensor.squeeze(0).to(param.device, dtype=param.dtype)
            if squeezed.shape == expected_shape:
                param.data.copy_(squeezed)
                logger.info(
                    "Fixed scale_shift_table shape from %s to %s for %s",
                    tuple(tensor.shape),
                    expected_shape,
                    self.config.model_family,
                )
            return

        logger.warning(
            "scale_shift_table shape mismatch persists (checkpoint=%s, expected=%s) for %s",
            tuple(tensor.shape),
            expected_shape,
            self.config.model_family,
        )

    def _load_transformer_weight(self, key: str):
        """Load a single transformer weight tensor from the checkpoint shards, if available."""
        if not self._transformer_model_path:
            return None
        try:
            import json
            import os

            from huggingface_hub import hf_hub_download
            from safetensors import safe_open
        except Exception:
            return None

        subfolder = self.MODEL_SUBFOLDER
        index_filename = "diffusion_pytorch_model.safetensors.index.json"
        weight_filename = None

        try:
            index_path = hf_hub_download(
                self._transformer_model_path,
                filename=os.path.join(subfolder, index_filename) if subfolder else index_filename,
                revision=self.config.revision,
                repo_type=None,
            )
            with open(index_path, "r") as f:
                index = json.load(f)
                weight_map = index.get("weight_map", {})
                weight_filename = weight_map.get(key)
        except Exception:
            weight_filename = None

        if weight_filename is None:
            # Try single-file shard fallback
            weight_filename = "diffusion_pytorch_model.safetensors"

        try:
            weight_path = hf_hub_download(
                self._transformer_model_path,
                filename=os.path.join(subfolder, weight_filename) if subfolder else weight_filename,
                revision=self.config.revision,
                repo_type=None,
            )
        except Exception:
            return None

        try:
            with safe_open(weight_path, framework="pt", device="cpu") as f:
                if key in f.keys():
                    return f.get_tensor(key)
        except Exception:
            return None
        return None

    def setup_training_noise_schedule(self):
        """
        Sana Video training uses its native flow-matching scheduler table and ignores shift overrides.
        """
        self.noise_schedule = FlowMatchEulerDiscreteScheduler.from_pretrained(
            get_model_config_path(self.config.model_family, self.config.pretrained_model_name_or_path),
            subfolder="scheduler",
            revision=self.config.revision,
        )
        fix_flow_match_euler_schedule_bounds(self.noise_schedule)
        # Lock Sana Video to the scheduler's built-in shift. Its sampler applies custom density before table lookup.
        self.config.flow_schedule_shift = None
        self.config.flow_schedule_auto_shift = False
        self.config.flow_use_beta_schedule = False
        self.config.flow_use_uniform_schedule = False
        return self.config, self.noise_schedule

    def sample_flow_sigmas(self, batch: dict, state: dict):
        """
        Sample positions from the configured density, then look them up in Sana Video's scheduler table.
        """
        if self._mixflow_enabled():
            return super().sample_flow_sigmas(batch=batch, state=state)
        bsz = batch["latents"].shape[0]
        num_train_timesteps = self.noise_schedule.config.num_train_timesteps
        if self._uses_flow_cubic_schedule():
            u = self._sample_flow_cubic_values(bsz, self.accelerator.device)
        else:
            u = torch.rand((bsz,), device=self.accelerator.device)
        indices = torch.clamp((u * num_train_timesteps).long(), max=num_train_timesteps - 1)
        scheduler_sigmas = self.noise_schedule.sigmas.to(device=self.accelerator.device, dtype=batch["latents"].dtype)
        scheduler_timesteps = self.noise_schedule.timesteps.to(device=self.accelerator.device)
        sigmas = scheduler_sigmas[indices]
        timesteps = scheduler_timesteps[indices]
        return sigmas, timesteps

    def loss(self, prepared_batch: dict, model_output, apply_conditioning_mask: bool = True):
        """
        Apply the flow-matching loss with SD3-style weighting for Sana.
        """
        if self.PREDICTION_TYPE is not PredictionTypes.FLOW_MATCHING:
            return super().loss(prepared_batch, model_output, apply_conditioning_mask)

        target = self.get_prediction_target(prepared_batch)
        model_pred = model_output["model_prediction"]
        if target is None:
            raise ValueError("Target is None. Cannot compute loss.")

        sigmas = prepared_batch.get("sigmas")
        weighting_scheme = getattr(self.config, "weighting_scheme", "none") or "none"
        if sigmas is None:
            weighting = torch.ones((model_pred.shape[0],), device=model_pred.device, dtype=model_pred.dtype)
        else:
            weighting = compute_loss_weighting_for_sd3(weighting_scheme, sigmas=sigmas.to(model_pred.device))
        weighting = weighting.view(weighting.shape[0], *([1] * (model_pred.dim() - 1)))

        loss = weighting * (model_pred.float() - target.float()) ** 2

        loss = apply_reflexflow(self, prepared_batch, model_pred, loss)
        loss = loss.mean(dim=list(range(1, len(loss.shape)))).mean()
        return loss

    def custom_model_card_schedule_info(self):
        output_args = []
        if self.config.flow_schedule_auto_shift:
            output_args.append("flow_schedule_auto_shift")
        if self.config.flow_schedule_shift is not None:
            output_args.append(f"shift={self.config.flow_schedule_shift}")
        if self.config.flow_use_beta_schedule:
            output_args.append(f"flow_beta_schedule_alpha={self.config.flow_beta_schedule_alpha}")
            output_args.append(f"flow_beta_schedule_beta={self.config.flow_beta_schedule_beta}")
        if self.config.flow_use_uniform_schedule:
            output_args.append(f"flow_use_uniform_schedule")
        output_str = f" (extra parameters={output_args})" if output_args else " (no special parameters set)"
        msg = f"SANA loaded flow matching logit-normal distribution scheduler{output_str}"
        logger.info(msg)
        return msg

    def check_user_config(self):
        """
        Checks self.config values against important issues.
        """
        if self.config.base_model_precision == "fp8-quanto":
            raise ValueError(
                f"{self.NAME} does not support fp8-quanto. Please use fp8-torchao or int8 precision level instead."
            )

        # Check if sana_motion_score is set
        if not hasattr(self.config, "sana_motion_score"):
            logger.info(
                f"{self.NAME}: 'sana_motion_score' not found in config. Defaulting to None (no motion score appended)."
            )

        if not hasattr(self.config, "sana_complex_human_instruction"):
            logger.info(f"{self.NAME}: 'sana_complex_human_instruction' not found in config. Defaulting to True.")

        if self.config.framerate is None:
            self.config.framerate = 16


from simpletuner.helpers.models.registry import ModelRegistry

ModelRegistry.register("sanavideo", SanaVideo)
