"""RGB flow sampling without an autoencoder."""

import inspect
from contextlib import nullcontext

import torch
from diffusers import DiffusionPipeline, FlowMatchEulerDiscreteScheduler
from diffusers.image_processor import VaeImageProcessor
from diffusers.loaders import SanaLoraLoaderMixin
from diffusers.pipelines.pipeline_utils import ImagePipelineOutput
from diffusers.utils.torch_utils import randn_tensor
from skrample.sampling.models import DataModel
from skrample.sampling.structured import Euler
from skrample.scheduling import Linear

from simpletuner.helpers.distillation.anyflow2.scheduler import NativeAnyFlow2EulerScheduler
from simpletuner.helpers.models.hdit_plus.pixel_grid import project_grid, validate_pixel_size
from simpletuner.helpers.models.hdit_plus.text import SIGLIP_LENGTH, UMT5_LENGTH, encode_stream, siglip_prompt
from simpletuner.helpers.training.custom_schedule import TwinFlowScheduler


class HDiTPlusPipeline(DiffusionPipeline, SanaLoraLoaderMixin):
    _callback_tensor_inputs = ["latents", "pred_original_sample"]
    _optional_components = ["text_encoder", "tokenizer", "text_encoder_2", "tokenizer_2"]

    def __init__(self, transformer, scheduler, text_encoder=None, tokenizer=None, text_encoder_2=None, tokenizer_2=None):
        super().__init__()
        if isinstance(scheduler, FlowMatchEulerDiscreteScheduler) and scheduler.config.shift == 0:
            scheduler = type(scheduler).from_config(scheduler.config, shift=1.0)
        self.image_processor = VaeImageProcessor(vae_scale_factor=1, do_convert_rgb=True)
        self.register_modules(
            transformer=transformer,
            scheduler=scheduler,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            text_encoder_2=text_encoder_2,
            tokenizer_2=tokenizer_2,
        )

    def encode_prompt(self, prompt):
        prompts = [prompt] if isinstance(prompt, str) else prompt
        if self.text_encoder is None and self.text_encoder_2 is None and any(text.strip() for text in prompts):
            raise ValueError("HDiT+ requires a text encoder or precomputed embeddings for a text prompt.")
        penultimate = self.transformer.config.text_attention_interval is None
        return (
            *(
                encode_stream(
                    self.tokenizer,
                    self.text_encoder,
                    [siglip_prompt(prompt) for prompt in prompts],
                    SIGLIP_LENGTH,
                    penultimate=penultimate,
                )
                if self.text_encoder is not None
                else (None, None)
            ),
            *(
                encode_stream(
                    self.tokenizer_2, self.text_encoder_2, prompts, UMT5_LENGTH, penultimate=penultimate, fit_json=True
                )
                if self.text_encoder_2 is not None
                else (None, None)
            ),
        )

    @staticmethod
    def _repeat_conditioning(conditioning, batch_size, repeats):
        return tuple(
            value.expand(batch_size, *value.shape[1:]).repeat_interleave(repeats, dim=0) if value is not None else None
            for value in conditioning
        )

    @torch.no_grad()
    def __call__(
        self,
        prompt=None,
        *,
        image=None,
        height=64,
        width=64,
        num_inference_steps=30,
        coarse_loops=None,
        pixel_size=None,
        enforce_pixel_grid=True,
        num_images_per_prompt=1,
        guidance_scale=1.0,
        negative_prompt=None,
        generator=None,
        output_type="pil",
        return_dict=True,
        callback_on_step_end=None,
        callback_on_step_end_tensor_inputs=("latents",),
        prompt_embeds=None,
        prompt_attention_mask=None,
        prompt_embeds_2=None,
        prompt_attention_mask_2=None,
        negative_prompt_embeds=None,
        negative_prompt_attention_mask=None,
        negative_prompt_embeds_2=None,
        negative_prompt_attention_mask_2=None,
    ):
        default_size = getattr(self.transformer.config, "pixel_size", None)
        if pixel_size is None:
            pixel_size = default_size
        if pixel_size is not None:
            if default_size is None:
                raise ValueError("This HDiT+ checkpoint has no pixel-size conditioning.")
            validate_pixel_size(pixel_size, height, width)
        if any(key not in self._callback_tensor_inputs for key in callback_on_step_end_tensor_inputs):
            raise ValueError(f"HDiT+ step callbacks support {self._callback_tensor_inputs}.")
        positive = (prompt_embeds, prompt_attention_mask, prompt_embeds_2, prompt_attention_mask_2)
        negative = (
            negative_prompt_embeds,
            negative_prompt_attention_mask,
            negative_prompt_embeds_2,
            negative_prompt_attention_mask_2,
        )
        if prompt is not None:
            if any(value is not None for value in positive):
                raise ValueError("Provide prompt or prompt embeddings to HDiT+, not both.")
            positive = self.encode_prompt(prompt)
        if guidance_scale > 1 and negative_prompt is not None:
            if any(value is not None for value in negative):
                raise ValueError("Provide negative_prompt or negative prompt embeddings to HDiT+, not both.")
            negative = self.encode_prompt(negative_prompt)

        batch_size = len(prompt) if isinstance(prompt, list) else 1
        for states in (positive[0], positive[2]):
            if states is not None:
                batch_size = states.shape[0]
                break

        positive = self._repeat_conditioning(positive, batch_size, num_images_per_prompt)
        negative = self._repeat_conditioning(negative, batch_size, num_images_per_prompt)
        reference = None
        if image is not None:
            if not self.transformer.config.reference_conditioning:
                raise ValueError("This HDiT+ checkpoint has no reference-image projection.")
            reference = self.image_processor.preprocess(image, height=height, width=width)
            if reference.shape[0] not in (1, batch_size):
                raise ValueError("Supply one reference image or one per prompt.")
            reference = reference.expand(batch_size, -1, -1, -1).repeat_interleave(num_images_per_prompt, dim=0)
            reference = reference.to(device=self._execution_device, dtype=self.transformer.dtype)
        batch_size *= num_images_per_prompt

        device = self._execution_device
        dtype = self.transformer.dtype
        image = randn_tensor((batch_size, 3, height, width), generator=generator, device=device, dtype=dtype)
        transformer_kwargs = {"reference": reference} if reference is not None else {}
        if pixel_size is not None:
            transformer_kwargs["pixel_size"] = pixel_size
        if coarse_loops is not None:
            transformer_kwargs["coarse_loops"] = coarse_loops
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        sigmas = getattr(self.scheduler, "sigmas", None)
        if sigmas is None:
            sigmas = self.scheduler.timesteps / self.scheduler.config.num_train_timesteps
        model_sigmas = sigmas.to(device=device, dtype=torch.float32)
        # Keep the checkpoint's shifted grid. Skrample's linear flow coordinates run from 0 (noise) to 1 (data).
        flow_steps = None
        if type(self.scheduler) is FlowMatchEulerDiscreteScheduler and not self.scheduler.config.stochastic_sampling:
            times = [1.0 - sigma for sigma in sigmas.tolist()]
            flow_steps = list(zip(times, times[1:]))
            euler, prediction, schedule = Euler(), DataModel(), Linear()
        else:
            takes_clean = self.scheduler.config.get("prediction_type") == "sample"
            step_kwargs = (
                {"generator": generator} if "generator" in inspect.signature(self.scheduler.step).parameters else {}
            )
        for step, timestep in enumerate(self.progress_bar(self.scheduler.timesteps)):
            sigma = model_sigmas[step].expand(batch_size)
            if getattr(self.transformer.config, "deltatime_type", None) is not None:
                if isinstance(self.scheduler, TwinFlowScheduler) and self.scheduler.stochast_ratio == 1.0:
                    # Few-step sampling predicts clean, then re-noises to the next sigma.
                    endpoint = sigma.new_zeros(())
                else:
                    endpoint = model_sigmas[step + 1] if step + 1 < len(model_sigmas) else sigma.new_zeros(())
                transformer_kwargs["r_timestep"] = endpoint.expand(batch_size)
            if (
                getattr(self.transformer.config, "expert_sigma_boundaries", None)
                and getattr(self.transformer.config, "expert_routing", "learned") == "learned"
            ):
                transformer_kwargs["expert_ids"] = self.transformer.router(sigma, *positive).argmax(-1)
            anyflow2 = isinstance(self.scheduler, NativeAnyFlow2EulerScheduler)
            with self.scheduler.prediction_context() if anyflow2 else nullcontext():
                clean = self.transformer(image, sigma, *positive, **transformer_kwargs)
                if guidance_scale > 1:
                    uncond_clean = self.transformer(image, sigma, *negative, **transformer_kwargs)
                    clean = torch.lerp(uncond_clean.float(), clean.float(), guidance_scale)
            if "r_timestep" in transformer_kwargs or anyflow2:
                # Undo the training head's near-clean velocity floor before Euler integration.
                velocity = self.transformer.velocity(image, clean, sigma)
                clean = image.float() - sigma.reshape(-1, 1, 1, 1) * velocity
            if flow_steps is not None:
                image = euler.sample(image.float(), clean.float(), flow_steps[step], prediction, schedule).final.to(dtype)
            else:
                output = clean if takes_clean else (image.float() - clean.float()) / sigma.reshape(-1, 1, 1, 1)
                image = self.scheduler.step(output, timestep, image, return_dict=False, **step_kwargs)[0].to(dtype)

            if callback_on_step_end is not None:
                tensors = {"latents": image, "pred_original_sample": clean}
                inputs = {key: tensors[key] for key in callback_on_step_end_tensor_inputs}
                outputs = callback_on_step_end(self, step, timestep, inputs)
                image = outputs.get("latents", image)

        if pixel_size is not None and enforce_pixel_grid:
            image = project_grid(image, pixel_size)
        if output_type == "latent":
            images = image
        else:
            images = ((image.float().clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).cpu().numpy()
            if output_type == "pil":
                images = self.numpy_to_pil(images)
            elif output_type != "np":
                raise ValueError(f"Unsupported HDiT+ output type: {output_type}.")
        self.maybe_free_model_hooks()
        return ImagePipelineOutput(images=images) if return_dict else (images,)
