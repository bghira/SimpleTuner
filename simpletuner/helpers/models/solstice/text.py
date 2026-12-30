import torch

PROMPT_MAX_LENGTH = 64
PROMPT_TEMPLATE = "pixel art, 32px, {}"


@torch.no_grad()
def encode_prompts(tokenizer, text_encoder, prompts):
    """Return T5Gemma states with zeroed padding, their mask, and their masked mean."""
    # The empty prompt is the unconditional prompt, and is used without the template.
    prompts = [PROMPT_TEMPLATE.format(prompt) if prompt else "" for prompt in prompts]
    inputs = tokenizer(prompts, padding="max_length", max_length=PROMPT_MAX_LENGTH, truncation=True, return_tensors="pt").to(
        text_encoder.device
    )
    mask = inputs.attention_mask.bool()
    states = text_encoder(**inputs).last_hidden_state.float()
    states = torch.where(mask[..., None], states, 0.0)
    pooled = states.sum(1) / mask.sum(1).clamp(min=1)[:, None]
    return states, mask, pooled
