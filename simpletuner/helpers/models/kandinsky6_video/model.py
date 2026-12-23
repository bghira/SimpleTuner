from functools import wraps

import torch
from diffusers import (
    AutoencoderKLHunyuanVideo,
    FlowMatchEulerDiscreteScheduler,
    Kandinsky6TI2VAPipeline,
    MMAudioVAE,
    MMAudioVocoder,
    PiflowScheduler,
)
from transformers import CLIPTextModel, CLIPTokenizer, Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor

from simpletuner.helpers.assistant_lora import load_assistant_adapter
from simpletuner.helpers.models.common import ModelTypes, PipelineTypes, PredictionTypes, VideoModelFoundation
from simpletuner.helpers.models.json_caption import prepare_text_inputs
from simpletuner.helpers.models.kandinsky_lora_loader import KandinskyLoraLoaderMixin
from simpletuner.helpers.models.registry import ModelRegistry
from simpletuner.helpers.scheduled_sampling.reflexflow import apply_reflexflow
from simpletuner.helpers.training.crepa import CrepaFeatureSource
from simpletuner.helpers.training.state_tracker import StateTracker
from simpletuner.helpers.training.tread import TREADRouter

from .transformer import Kandinsky6Transformer


class Kandinsky6Pipeline(KandinskyLoraLoaderMixin, Kandinsky6TI2VAPipeline):
    @staticmethod
    def _get_prompt_embeds(prompt, tokenizer, text_encoder, tokenizer_2, text_encoder_2, max_sequence_length, device):
        # Diffusers passes the same captions to both encoders. Only fit the templated Qwen inputs.
        def qwen_inputs(*, text, max_length, **kwargs):
            def prepare(caption, formatted):
                return prepare_text_inputs(
                    tokenizer.tokenizer, caption, max_length, render=lambda item: formatted.replace(caption, item, 1)
                )

            fitted = [prepare(item, full) for item, full in zip(prompt, text, strict=True)]
            return tokenizer(text=fitted, max_length=max_length, **kwargs)

        return Kandinsky6TI2VAPipeline._get_prompt_embeds(
            prompt, qwen_inputs, text_encoder, tokenizer_2, text_encoder_2, max_sequence_length, device
        )

    @wraps(Kandinsky6TI2VAPipeline.__call__)
    def __call__(self, *args, **kwargs):
        images = kwargs.get("image")
        if not isinstance(images, tuple):
            return super().__call__(*args, **kwargs)
        if len(images) != 2:
            raise ValueError("Kandinsky 6 expects a pair of first and last reference images.")
        kwargs["image"], last = images
        last_latent = None

        def append_last_frame(module, args, call):
            nonlocal last_latent
            states = call["hidden_states"]
            if last_latent is None:
                last_latent = self.encode_image(
                    last,
                    states.shape[2] * self.vae_scale_factor_spatial,
                    states.shape[3] * self.vae_scale_factor_spatial,
                    states.device,
                    states.dtype,
                    kwargs.get("num_videos_per_prompt", 1),
                    kwargs.get("generator"),
                )[:, None]
            if last_latent.shape[0] != states.shape[0]:
                raise ValueError("A Kandinsky 6 first/last frame pair conditions one prompt.")
            last_state = torch.cat(
                (last_latent, torch.zeros_like(last_latent), torch.ones_like(last_latent[..., :1])), dim=-1
            )
            call["hidden_states"] = torch.cat((states, last_state), dim=1)
            types = call["visual_token_type_ids"]
            call["visual_token_type_ids"] = torch.cat((types, types[:, -1:]), dim=1)
            time, height, width = call["visual_rope_pos"]
            call["visual_rope_pos"] = (torch.cat((time, time[-2:-1])), height, width)
            return args, call

        def remove_last_frame(module, args, output):
            video, *audio = output
            return (video[:, :-1], *audio)

        # Reuse the upstream first-frame pipeline, keeping the extra tail outside the sampler's state.
        with (
            self.transformer.register_forward_pre_hook(append_last_frame, with_kwargs=True),
            self.transformer.register_forward_hook(remove_last_frame),
        ):
            return super().__call__(*args, **kwargs)


class Kandinsky6Video(VideoModelFoundation):
    FITS_JSON_CAPTIONS = True
    NAME = "Kandinsky 6 Video"
    MODEL_DESCRIPTION = "Kandinsky 6 Pro video diffusion transformer"
    ENABLED_IN_WIZARD = True
    PREDICTION_TYPE = PredictionTypes.FLOW_MATCHING
    MODEL_TYPE = ModelTypes.TRANSFORMER
    MODEL_CLASS = Kandinsky6Transformer
    MODEL_SUBFOLDER = "transformer"
    MODEL_LICENSE = "mit"
    AUTOENCODER_CLASS = AutoencoderKLHunyuanVideo
    LATENT_CHANNEL_COUNT = 16
    DEFAULT_AUDIO_SAMPLE_RATE = 44_100
    audio_vae = None
    vocoder = None
    PIPELINE_CLASSES = {PipelineTypes.TEXT2IMG: Kandinsky6Pipeline, PipelineTypes.IMG2VIDEO: Kandinsky6Pipeline}
    DEFAULT_NOISE_SCHEDULER = "flow_matching"
    DEFAULT_MODEL_FLAVOUR = "pro-distill-5s-int8-convrot"
    HUGGINGFACE_PATHS = {
        DEFAULT_MODEL_FLAVOUR: "kandinskylab/Kandinsky-6.0-Pro-distill-5s-INT8-ConvRot",
        "pro-5s-int8-convrot": "kandinskylab/Kandinsky-6.0-Pro-5s-INT8-ConvRot",
        "pro-5s": "kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers",
        "pro-distill-5s": "kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers",
    }
    piflow_scheduler = None
    DEFAULT_LORA_TARGET = [
        f"{attention}.{projection}"
        for attention in ("video_dec_block.self_attention", "video_dec_block.cross_attention")
        for projection in ("to_query", "to_key", "to_value", "out_layer")
    ]
    SLIDER_LORA_TARGET = [
        f"video_dec_block.self_attention.{projection}" for projection in ("to_query", "to_key", "to_value", "out_layer")
    ] + ["video_time_embeddings.timestep_embedder.linear_1", "video_time_embeddings.timestep_embedder.linear_2"]
    TEXT_ENCODER_CONFIGURATION = {
        "text_encoder": {
            "name": "Qwen2.5-VL",
            "tokenizer": Qwen2_5_VLProcessor,
            "tokenizer_subfolder": "tokenizer",
            "model": Qwen2_5_VLForConditionalGeneration,
            "subfolder": "text_encoder",
        },
        "text_encoder_2": {
            "name": "CLIP-L/14",
            "tokenizer": CLIPTokenizer,
            "tokenizer_subfolder": "tokenizer_2",
            "model": CLIPTextModel,
            "subfolder": "text_encoder_2",
        },
    }

    def check_user_config(self):
        self._validate_xm_support()
        if self.config.model_type == "lora" and self.config.lora_type != "standard":
            raise ValueError("Kandinsky 6 supports standard PEFT LoRA, not LyCORIS.")
        if getattr(self.config, "train_text_encoder", False):
            raise ValueError("Kandinsky 6 trains transformer adapters only, not the text encoders.")
        if getattr(self.config, "tread_config", None) and self._uses_alternate_distillation():
            raise ValueError("Kandinsky 6 cannot combine TREAD with AnyFlow or TwinFlow teacher passes.")
        if getattr(getattr(self, "xm_config", None), "enabled", False) and self._uses_alternate_distillation():
            raise ValueError("Kandinsky 6 XM noise candidates cannot be combined with AnyFlow or TwinFlow.")
        if getattr(self.config, "crepa_enabled", False) and (
            CrepaFeatureSource.from_config(self.config) is CrepaFeatureSource.SELF_FLOW
        ):
            if getattr(self.config, "scheduled_sampling_max_step_offset", 0):
                raise ValueError("Kandinsky 6 scheduled sampling requires one timestep per clip, not CREPA Self-Flow.")
            if self._uses_alternate_distillation():
                raise ValueError("Kandinsky 6 CREPA Self-Flow cannot be combined with AnyFlow or TwinFlow.")
        if int(self.config.aspect_bucket_alignment) % 16:
            raise ValueError("Kandinsky 6 requires aspect_bucket_alignment to be a multiple of 16.")
        if self.config.framerate is None:
            self.config.framerate = 24
        if self.piflow_scheduler is not None:
            if self._uses_alternate_distillation():
                raise ValueError("Use non-distilled Kandinsky 6 Pro for AnyFlow or TwinFlow; PiFlow predicts a policy grid.")

    def _uses_alternate_distillation(self):
        method = getattr(self.config, "distillation_method", None)
        return getattr(method, "value", method) == "anyflow" or getattr(self.config, "twinflow_enabled", False)

    def load_model(self, move_to_device=True):
        # Avoid casting the checkpoint's FP32 timestep embeddings during the device move.
        super().load_model(move_to_device=False)
        config = self.model.config
        n_grid = self.piflow_scheduler.config.n_grid if self.piflow_scheduler is not None else 1
        if config.out_visual_dim != config.in_visual_dim * n_grid:
            raise ValueError("Kandinsky 6 transformer output does not match its checkpoint scheduler.")
        if move_to_device and not self._ramtorch_enabled():
            self.model.to(self.accelerator.device)

    def pretrained_load_args(self, load_args):
        args = super().pretrained_load_args(load_args)
        # Use the same source as ModelFoundation.load_model, including a separately supplied transformer.
        path = self.config.pretrained_transformer_model_name_or_path or self.config.pretrained_model_name_or_path
        subfolder = self.MODEL_SUBFOLDER
        if self.config.pretrained_transformer_model_name_or_path:
            subfolder = self.config.pretrained_transformer_subfolder
            if str(subfolder).lower() == "none":
                subfolder = None
        model_config = self.MODEL_CLASS.load_config(path, subfolder=subfolder, revision=self.config.revision)
        if (model_config.get("quantization_config") or {}).get("quant_method") == "comfy":
            if self.config.model_type != "lora":
                raise ValueError("Kandinsky 6 INT8 ConvRot supports PEFT LoRA only.")
            if self.config.base_model_precision != "no_change" or args.get("quantization_config") is not None:
                raise ValueError("Kandinsky 6 ConvRot is already quantized. Set base_model_precision to no_change.")
            if self.config.weight_dtype != torch.bfloat16:
                raise ValueError("Kandinsky 6 INT8 ConvRot requires bf16 mixed precision.")
        return args

    def setup_training_noise_schedule(self):
        source = FlowMatchEulerDiscreteScheduler.load_config(
            self._model_config_path(), subfolder="scheduler", revision=self.config.revision
        )
        if source["_class_name"] == "PiflowScheduler":
            self.piflow_scheduler = PiflowScheduler.from_config(source)
        return super().setup_training_noise_schedule()

    def requires_special_scheduler_setup(self):
        return self.piflow_scheduler is not None

    def _load_scheduler_for_pipeline(self, pipeline_type):
        return PiflowScheduler.from_config(self.piflow_scheduler.config)

    def uses_validation_negative_prompt(self):
        return self.piflow_scheduler is None and not getattr(self.config, "twinflow_enabled", False)

    @classmethod
    def max_swappable_blocks(cls, config=None):
        return 59

    def tread_init(self):
        routes = self.config.tread_config.get("routes")
        if not routes:
            raise ValueError("Kandinsky 6 TREAD requires at least one route.")
        self.unwrap_model(self.model).set_router(
            TREADRouter(seed=self.config.seed if self.config.seed is not None else 42, device=self.accelerator.device),
            routes,
        )

    @classmethod
    def supports_assistant_lora(cls, config=None):
        return (
            config is not None
            and bool(getattr(config, "assistant_lora_path", None))
            and not getattr(config, "disable_assistant_lora", False)
        )

    def post_model_load_setup(self):
        super().post_model_load_setup()
        transformer = self.unwrap_model(self.model)
        transformer.configure_block_swap(self.config.musubi_blocks_to_swap, self.config.musubi_block_swap_device)
        if self.crepa_regularizer is not None and self.crepa_regularizer.use_self_flow_features:
            transformer.enable_self_flow()
        if getattr(self.config, "twinflow_enabled", False):
            transformer.enable_time_sign_conditioning()
        if self.config.model_type == "lora" and self.supports_assistant_lora(self.config):
            self.assistant_lora_loaded = load_assistant_adapter(
                transformer=transformer,
                pipeline_cls=Kandinsky6Pipeline,
                lora_path=self.config.assistant_lora_path,
                adapter_name=self.assistant_adapter_name,
                weight_name=getattr(self.config, "assistant_lora_weight_name", None),
                low_cpu_mem_usage=getattr(self.config, "low_cpu_mem_usage", False),
            )

    def get_lora_save_layers(self):
        modules = super().get_lora_save_layers() or []
        transformer = self.unwrap_model(self.model)
        modules.extend(name for name in ("time_sign_embedding", "delta_time_embed") if hasattr(transformer, name))
        return modules or None

    def supports_conditioning_dataset(self):
        return True

    def requires_conditioning_latents(self):
        return True

    def validation_preserves_reference_images(self):
        return True

    def requires_validation_edit_captions(self):
        return any(dataset.conditioning_datasets for dataset in StateTracker.get_datasets("video").values())

    def prepare_batch_conditions(self, batch, state):
        references = batch.get("conditioning_latents")
        batch = super().prepare_batch_conditions(batch, state)
        if isinstance(references, list) and references:
            batch["conditioning_latents"] = references
        audio = batch.get("audio_latent_batch")
        if audio is not None:
            if getattr(getattr(self, "xm_config", None), "enabled", False):
                raise ValueError("Kandinsky 6 XM noise candidates do not support paired audio.")
            if self._uses_alternate_distillation():
                raise ValueError("Kandinsky 6 paired audio training does not support AnyFlow or TwinFlow.")
            present = batch.get("audio_latent_mask")
            if present is not None and not bool(present.all()):
                raise ValueError("Each example in a Kandinsky 6 paired batch must have audio.")
            audio = audio.transpose(1, 2).to(device=batch["latents"].device, dtype=self.config.weight_dtype)
            noise = torch.randn_like(audio)
            sigma = batch.get("mixflow_interpolation_sigmas", batch["sigmas"])
            if "k6_self_flow_audio_sigma" in batch:
                sigma = batch["k6_self_flow_audio_sigma"]
                batch["audio_timesteps"] = batch["k6_text_timestep"].float()
                batch["crepa_teacher_audio_timesteps"] = batch["crepa_teacher_timesteps"]
                batch["crepa_teacher_audio_noisy_latents"] = audio.lerp(
                    noise, batch["crepa_teacher_sigmas"].reshape(-1, 1, 1).to(audio)
                )
            batch["audio_latents"] = audio
            batch["audio_noise"] = noise
            batch["audio_noisy_latents"] = audio.lerp(noise, sigma.reshape(-1, 1, 1).to(audio))
            batch["audio_target"] = noise - audio
        return batch

    def supports_audio_inputs(self):
        return True

    def uses_audio_latents(self):
        return True

    def get_vae_for_dataset_type(self, dataset_type):
        if dataset_type != "audio":
            return super().get_vae_for_dataset_type(dataset_type)
        if self.audio_vae is None:
            self.audio_vae = (
                MMAudioVAE.from_pretrained(
                    self._model_config_path(),
                    subfolder="audio_vae",
                    revision=self.config.revision,
                    torch_dtype=torch.float32,
                )
                .requires_grad_(False)
                .eval()
            )
        return self.audio_vae

    def encode_cache_batch(self, vae, samples, metadata_entries=None):
        if not isinstance(vae, MMAudioVAE):
            return super().encode_cache_batch(vae, samples, metadata_entries=metadata_entries)
        if samples.ndim != 3 or samples.shape[1] != 1:
            raise ValueError("Kandinsky 6 audio cache expects mono waveform samples.")
        for entry in metadata_entries or ():
            rate = entry["metadata"].get("sample_rate")
            if rate is not None and int(rate) != vae.config.sample_rate:
                raise ValueError(f"Kandinsky 6 needs {vae.config.sample_rate} Hz audio. Set the dataset audio sample_rate.")
        pad = -samples.shape[-1] % vae.latent_hop_length
        return vae.encode(torch.nn.functional.pad(samples[:, 0], (0, pad)))

    def load_validation_models(self, pipeline=None, pipeline_type=None):
        if pipeline is None or not self._data_has_audio:
            return
        model_path = self._model_config_path()
        pipeline.audio_vae = self.get_vae_for_dataset_type("audio").to(self.accelerator.device)
        if self.vocoder is None:
            self.vocoder = (
                MMAudioVocoder.from_pretrained(
                    model_path,
                    subfolder="vocoder",
                    revision=self.config.revision,
                    torch_dtype=self.config.weight_dtype,
                )
                .requires_grad_(False)
                .eval()
            )
        pipeline.vocoder = self.vocoder.to(self.accelerator.device)
        pipeline.audio_sample_rate = pipeline.audio_vae.config.sample_rate
        pipeline.audio_latent_hop_length = pipeline.audio_vae.latent_hop_length

    def unload_validation_models(self):
        for component in (self.audio_vae, self.vocoder):
            if component is not None:
                component.to("cpu")

    def unload_vae(self):
        super().unload_vae()
        if self.audio_vae is not None:
            self.audio_vae.to("cpu")

    def validation_audio_sample_rate(self):
        return self.DEFAULT_AUDIO_SAMPLE_RATE if self._data_has_audio else None

    def _get_additional_lora_targets(self):
        if not self._data_has_audio:
            return []
        if getattr(self.config, "slider_lora_target", False):
            return [f"audio_dec_block.self_attention.{proj}" for proj in ("to_query", "to_key", "to_value", "out_layer")] + [
                "audio_time_embeddings.timestep_embedder.linear_1",
                "audio_time_embeddings.timestep_embedder.linear_2",
            ]
        return [
            f"{part}.{projection}"
            for part in (
                "audio_dec_block.self_attention",
                "audio_dec_block.cross_attention",
                "av_cross_attention",
                "va_cross_attention",
            )
            for projection in ("to_query", "to_key", "to_value", "out_layer")
        ]

    def loss(self, prepared_batch, model_output, apply_conditioning_mask=True):
        loss = super().loss(prepared_batch, model_output, apply_conditioning_mask=apply_conditioning_mask)
        prediction = model_output.get("audio_prediction")
        if prediction is not None:
            audio_loss = torch.nn.functional.mse_loss(
                prediction.float(), prepared_batch["audio_target"].float(), reduction="none"
            )
            audio_loss = apply_reflexflow(self, prepared_batch, prediction, audio_loss, audio=True).mean()
            loss = loss + float(getattr(self.config, "audio_loss_weight", 1.0)) * audio_loss
        return loss

    def get_pipeline(self, pipeline_type=PipelineTypes.TEXT2IMG, load_base_model=True):
        # Never let Diffusers load or replace the trainable transformer's quantized weights.
        return super().get_pipeline(pipeline_type, load_base_model=False)

    def _encode_prompts(self, prompts, is_negative_prompt=False):
        embeds, pooled, mask = Kandinsky6Pipeline._get_prompt_embeds(
            prompts,
            self.tokenizers[0],
            self.text_encoders[0],
            self.tokenizers[1],
            self.text_encoders[1],
            self.config.tokenizer_max_length or 1024,
            self.accelerator.device,
        )
        if mask is None:
            mask = torch.ones(embeds.shape[:2], device=embeds.device, dtype=torch.bool)
        return {"prompt_embeds": embeds, "pooled_prompt_embeds": pooled, "attention_masks": mask}

    def collate_prompt_embeds(self, text_encoder_output):
        return {
            "prompt_embeds": torch.stack([item["prompt_embeds"].squeeze(0) for item in text_encoder_output]),
            "pooled_prompt_embeds": torch.stack([item["pooled_prompt_embeds"].flatten() for item in text_encoder_output]),
            "attention_masks": torch.stack([item["attention_masks"].flatten() for item in text_encoder_output]),
        }

    def convert_text_embed_for_pipeline(self, text_embedding):
        # Diffusers 0.43 accepts precomputed embeddings but not their attention mask in __call__.
        # Validation encodes one prompt at a time, so remove its right padding before passing it in.
        embeds = text_embedding["prompt_embeds"]
        mask = text_embedding["attention_masks"].bool()
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        if mask.shape[0] != 1:
            raise ValueError("Kandinsky 6 validation expects one cached prompt at a time.")
        return {"prompt_embeds": embeds[..., mask[0], :], "pooled_prompt_embeds": text_embedding["pooled_prompt_embeds"]}

    def convert_negative_text_embed_for_pipeline(self, text_embedding):
        return {f"negative_{key}": value for key, value in self.convert_text_embed_for_pipeline(text_embedding).items()}

    def update_pipeline_call_kwargs(self, pipeline_kwargs):
        pipeline_kwargs = super().update_pipeline_call_kwargs(pipeline_kwargs)
        image = pipeline_kwargs.get("image")
        if isinstance(image, list) and len(image) == 2:
            pipeline_kwargs["image"] = tuple(image)
        real_cfg = pipeline_kwargs.pop("guidance_scale_real", None)
        if self.piflow_scheduler is not None or getattr(self.config, "twinflow_enabled", False):
            pipeline_kwargs["guidance_scale"] = 1.0
        elif real_cfg is not None:
            pipeline_kwargs["guidance_scale"] = float(real_cfg)
        num_frames = pipeline_kwargs.get("num_frames") or self.config.validation_num_video_frames
        if num_frames is not None:
            pipeline_kwargs["num_frames"] = self.adjust_video_frames(int(num_frames))
        pipeline_kwargs.update(sample_audio=self._data_has_audio, frame_rate=float(self.config.framerate))
        return pipeline_kwargs

    @classmethod
    def adjust_video_frames(cls, num_frames):
        return max(1, 1 + 4 * ((num_frames - 1) // 4))

    def scale_vae_latents_for_cache(self, latents, vae):
        return latents * vae.config.scaling_factor

    def _video_inputs(self, noisy_latents, references, force_keep):
        latents = noisy_latents.permute(0, 2, 3, 4, 1)
        transformer = self.unwrap_model(self.model)
        frames = latents.shape[1]
        patch_t, patch_h, patch_w = transformer.config.patch_size
        roles = rope = None
        count = 0
        if references is not None and (not isinstance(references, list) or references):
            references = references if isinstance(references, list) else [references]
            if len(references) not in (1, 2) or patch_t != 1:
                raise ValueError("Kandinsky 6 expects one or two reference images with temporal patch size 1.")
            references = [value.unsqueeze(2) if value.ndim == 4 else value for value in references]
            if any(value.shape != noisy_latents[:, :, :1].shape for value in references):
                raise ValueError(
                    "Kandinsky 6 reference image latents must match the target video's batch, channels and size."
                )
            count = len(references)
            refs = torch.cat(references, dim=2).to(noisy_latents).permute(0, 2, 3, 4, 1)
            latents = torch.cat((latents, refs), dim=1)
            roles = torch.zeros((latents.shape[0], frames + count), dtype=torch.long, device=latents.device)
            roles[:, frames:] = 1
            time = torch.arange(frames, device=latents.device)
            time = torch.cat((time, time[:1] if count == 1 else time[[0, -1]]))
            rope = (
                time,
                torch.arange(latents.shape[2] // patch_h, device=latents.device),
                torch.arange(latents.shape[3] // patch_w, device=latents.device),
            )
        if transformer.config.visual_cond:
            mask = torch.zeros_like(latents[..., :1])
            mask[:, frames:] = 1
            latents = torch.cat((latents, torch.zeros_like(latents), mask), dim=-1)
        if count or force_keep is not None:
            tokens_per_frame = (latents.shape[2] // patch_h) * (latents.shape[3] // patch_w)
            if force_keep is None:
                force_keep = torch.zeros(
                    (latents.shape[0], frames // patch_t * tokens_per_frame), dtype=torch.bool, device=latents.device
                )
            else:
                force_keep = force_keep.reshape(latents.shape[0], -1).to(device=latents.device, dtype=torch.bool)
            if count:
                force_keep = torch.nn.functional.pad(force_keep, (0, count * tokens_per_frame), value=True)
        return latents, roles, rope, force_keep

    def _crepa_capture_layers(self, crepa):
        return {layer for layer in (crepa.block_index, crepa.teacher_block_index) if layer is not None} or None

    def supports_crepa_self_flow(self):
        return True

    def _prepare_crepa_self_flow_batch(self, batch, state):
        batch["k6_text_timestep"] = batch["timesteps"]
        batch["k6_self_flow_audio_sigma"] = batch["sigmas"]
        return self._prepare_video_crepa_self_flow_batch(batch, state)

    def model_predict(self, prepared_batch):
        if self._xm_noise_candidates_enabled(prepared_batch):
            self._prepare_xm_noise_candidates(prepared_batch, family_name=self.NAME)
            output = self._model_predict_single(prepared_batch)
            output["xm_candidate_count"] = self.xm_config.candidate_count
            return output
        return self._model_predict_single(prepared_batch)

    def _model_predict_single(self, prepared_batch):
        noisy = prepared_batch["noisy_latents"]
        latents, roles, rope, keep = self._video_inputs(
            noisy, prepared_batch.get("conditioning_latents"), prepared_batch.get("force_keep_mask")
        )
        frames = noisy.shape[2]
        hidden = self._new_hidden_state_buffer()
        attention_mask = prepared_batch.get("encoder_attention_mask")
        timestep = prepared_batch["timesteps"].float()
        text_timestep = None
        if timestep.ndim == 2:
            text_timestep = prepared_batch["k6_text_timestep"].float()
            if roles is not None:
                reference_tokens = keep.shape[1] - timestep.shape[1]
                timestep = torch.cat((timestep, text_timestep[:, None].expand(-1, reference_tokens)), dim=1)
        kwargs = dict(
            hidden_states=latents,
            audio_hidden_states=prepared_batch.get("audio_noisy_latents"),
            encoder_hidden_states=prepared_batch["encoder_hidden_states"],
            pooled_projections=prepared_batch["added_cond_kwargs"]["text_embeds"],
            encoder_attention_mask=attention_mask.bool() if attention_mask is not None else None,
            timestep=timestep,
            text_timestep=text_timestep,
            audio_timestep=prepared_batch.get("audio_timesteps"),
            timestep_sign=prepared_batch.get("twinflow_time_sign"),
            visual_token_type_ids=roles,
            visual_rope_pos=rope,
            force_keep_mask=keep,
            hidden_states_buffer=hidden,
            capture_video_frames=frames,
            return_dict=False,
        )
        self._apply_flowmap_r_timestep_kwargs(kwargs, prepared_batch)
        video, *audio = self.model(**kwargs)
        # PiFlow's last grid entry is the velocity at the source sigma. Plain flow matching has one entry.
        prediction = video[:, :frames, ..., -noisy.shape[1] :].permute(0, 4, 1, 2, 3)
        crepa = getattr(self, "crepa_regularizer", None)
        capture = prepared_batch.get("crepa_capture_block_index", crepa.block_index if crepa else None)
        return {
            "model_prediction": prediction,
            "audio_prediction": audio[0][..., -prepared_batch["audio_target"].shape[-1] :] if audio else None,
            "hidden_states_buffer": hidden,
            "crepa_hidden_states": hidden.get(f"layer_{capture}") if hidden is not None and capture is not None else None,
        }


ModelRegistry.register("kandinsky6_video", Kandinsky6Video)
