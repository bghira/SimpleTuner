"""RGBA flow sampling without an autoencoder."""

import torch
from diffusers import DiffusionPipeline
from diffusers.pipelines.pipeline_utils import ImagePipelineOutput
from diffusers.utils.torch_utils import randn_tensor

from simpletuner.helpers.models.solstice.text import encode_prompts

IMAGE_SIZE = 32
GUIDANCE_MAX_SIGMA = 0.75  # the model is sampled without guidance above this noise level


class SolsticePipeline(DiffusionPipeline):
    _optional_components = ["text_encoder", "tokenizer"]
    _callback_tensor_inputs = ["latents", "pred_original_sample"]

    def __init__(self, transformer, scheduler, text_encoder=None, tokenizer=None):
        super().__init__()
        self.register_modules(transformer=transformer, scheduler=scheduler, text_encoder=text_encoder, tokenizer=tokenizer)

    @torch.no_grad()
    def __call__(
        self,
        prompt=None,
        *,
        height=IMAGE_SIZE,
        width=IMAGE_SIZE,
        num_inference_steps=30,
        guidance_scale=4.0,
        negative_prompt="",
        num_images_per_prompt=1,
        generator=None,
        output_type="pil",
        return_dict=True,
        prompt_embeds=None,
        prompt_attention_mask=None,
        pooled_prompt_embeds=None,
        negative_prompt_embeds=None,
        negative_prompt_attention_mask=None,
        negative_pooled_prompt_embeds=None,
        callback_on_step_end=None,
        callback_on_step_end_tensor_inputs=("latents",),
    ):
        if (height, width) != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"Solstice generates {IMAGE_SIZE}x{IMAGE_SIZE} images, but {width}x{height} was requested.")
        if any(key not in self._callback_tensor_inputs for key in callback_on_step_end_tensor_inputs):
            raise ValueError(f"Solstice step callbacks support {self._callback_tensor_inputs}.")
        device = self._execution_device
        positive = (prompt_embeds, prompt_attention_mask, pooled_prompt_embeds)
        negative = (negative_prompt_embeds, negative_prompt_attention_mask, negative_pooled_prompt_embeds)
        if prompt is not None:
            positive = encode_prompts(self.tokenizer, self.text_encoder, [prompt] if isinstance(prompt, str) else prompt)
        if guidance_scale != 1 and negative_prompt_embeds is None:
            negative = encode_prompts(
                self.tokenizer,
                self.text_encoder,
                [negative_prompt] if isinstance(negative_prompt, str) else negative_prompt,
            )

        dtype = self.transformer.dtype
        prompt_count = positive[0].shape[0]
        batch_size = prompt_count * num_images_per_prompt

        def prepare(states, mask, pooled):
            values = (states.to(dtype), mask, pooled.to(dtype))
            sizes = [value.shape[0] for value in values]
            if len(set(sizes)) != 1 or sizes[0] not in (1, prompt_count):
                raise ValueError(f"Conditioning batch sizes must all be 1 or {prompt_count}, but received {sizes}.")
            return [value.to(device).repeat_interleave(batch_size // sizes[0], dim=0) for value in values]

        positive = prepare(*positive)
        if guidance_scale != 1:
            negative = prepare(*negative)
        self_condition = None

        def predict_flow(image, sigma):
            nonlocal self_condition
            timestep = torch.full((batch_size,), sigma, device=device)

            def predict(conditioning):
                return self.transformer(image.to(dtype), timestep, *conditioning, self_condition=self_condition).float()

            flow = predict(positive)
            if guidance_scale != 1 and sigma <= GUIDANCE_MAX_SIGMA + 1e-5:
                flow = torch.lerp(predict(negative), flow, guidance_scale)
            self_condition = (image - sigma * flow).clamp(-1, 1)
            return flow

        # Heun's method on a uniform grid. The last step is an Euler step.
        image = randn_tensor((batch_size, 4, IMAGE_SIZE, IMAGE_SIZE), generator=generator, device=device)
        sigmas = torch.linspace(1, 0, num_inference_steps + 1).tolist()
        for index in self.progress_bar(range(num_inference_steps)):
            step = sigmas[index + 1] - sigmas[index]
            flow = predict_flow(image, sigmas[index])
            if index < num_inference_steps - 1:
                flow = 0.5 * (flow + predict_flow(image + step * flow, sigmas[index + 1]))
            image = image + step * flow
            if callback_on_step_end is not None:
                # The preview shows the predicted sprite on black.
                preview = torch.where(self_condition[:, 3:] > 0, self_condition[:, :3], -1.0)
                tensors = {"latents": image, "pred_original_sample": preview}
                inputs = {key: tensors[key] for key in callback_on_step_end_tensor_inputs}
                outputs = callback_on_step_end(self, index, sigmas[index] * 1000, inputs)
                image = (outputs or {}).get("latents", image)

        if output_type != "latent":
            # Alpha is binary, and transparent pixels are black.
            opaque = image[:, 3:] > 0
            image = torch.cat([(image[:, :3].clamp(-1, 1) + 1) / 2 * opaque, opaque], 1)
            image = image.permute(0, 2, 3, 1).cpu().numpy()
            if output_type == "pil":
                image = self.numpy_to_pil(image)
        self.maybe_free_model_hooks()
        return ImagePipelineOutput(images=image) if return_dict else (image,)
