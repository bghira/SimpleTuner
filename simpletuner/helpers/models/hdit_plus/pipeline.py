"""RGB flow sampling without an autoencoder."""

import torch
from diffusers import DiffusionPipeline
from diffusers.image_processor import VaeImageProcessor
from diffusers.pipelines.pipeline_utils import ImagePipelineOutput
from diffusers.utils.torch_utils import randn_tensor

from simpletuner.helpers.models.hdit_plus.text import SIGLIP_LENGTH, UMT5_LENGTH, encode_stream, siglip_prompt


class HDiTPlusPipeline(DiffusionPipeline):
    _callback_tensor_inputs = ["latents", "pred_original_sample"]
    _optional_components = ["text_encoder", "tokenizer", "text_encoder_2", "tokenizer_2"]

    def __init__(self, transformer, scheduler, text_encoder=None, tokenizer=None, text_encoder_2=None, tokenizer_2=None):
        super().__init__()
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
                encode_stream(self.tokenizer_2, self.text_encoder_2, prompts, UMT5_LENGTH, penultimate=penultimate)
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
        if any(key not in self._callback_tensor_inputs for key in callback_on_step_end_tensor_inputs):
            raise ValueError(f"HDiT+ step callbacks support {self._callback_tensor_inputs}.")
        preview_clean = callback_on_step_end is not None and "pred_original_sample" in callback_on_step_end_tensor_inputs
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
        if coarse_loops is not None:
            transformer_kwargs["coarse_loops"] = coarse_loops
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        for step, timestep in enumerate(self.progress_bar(self.scheduler.timesteps)):
            sigma = (timestep.float() / self.scheduler.config.num_train_timesteps).expand(batch_size)
            clean = self.transformer(image, sigma, *positive, **transformer_kwargs)
            velocity = self.transformer.velocity(image, clean, sigma)
            if guidance_scale > 1:
                uncond_clean = self.transformer(image, sigma, *negative, **transformer_kwargs)
                uncond = self.transformer.velocity(image, uncond_clean, sigma)
                velocity = uncond + guidance_scale * (velocity - uncond)
                if preview_clean:
                    clean = torch.lerp(uncond_clean.float(), clean.float(), guidance_scale)
            image = self.scheduler.step(velocity, timestep, image, return_dict=False)[0].to(dtype)

            if callback_on_step_end is not None:
                tensors = {"latents": image, "pred_original_sample": clean}
                inputs = {key: tensors[key] for key in callback_on_step_end_tensor_inputs}
                outputs = callback_on_step_end(self, step, timestep, inputs)
                image = outputs.get("latents", image)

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
