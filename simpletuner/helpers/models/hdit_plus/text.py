"""Frozen text conditioning shared during training and sampling."""

import json

import torch
import torch.nn.functional as F

SIGLIP_REPO = "fancyfeast/so400m-long"
UMT5_REPO = "google/umt5-base"
SIGLIP_LENGTH = 256
UMT5_LENGTH = 512


def siglip_prompt(prompt: str) -> str:
    if not prompt.lstrip().startswith("{"):
        return prompt
    try:
        caption = json.loads(prompt)
    except json.JSONDecodeError:
        return prompt
    description = caption.get("high_level_description")
    return description if isinstance(description, str) else prompt


@torch.no_grad()
def encode_stream(tokenizer, encoder, prompts, max_length, *, penultimate):
    batch = tokenizer(
        prompts, padding=True, truncation=True, max_length=max_length, return_attention_mask=True, return_tensors="pt"
    )
    batch = batch.to(encoder.device)
    outputs = encoder(input_ids=batch.input_ids, attention_mask=batch.attention_mask, output_hidden_states=penultimate)
    states = outputs.hidden_states[-2] if penultimate else outputs.last_hidden_state
    pad = max_length - states.shape[1]
    present = torch.tensor([bool(prompt.strip()) for prompt in prompts], device=states.device)
    mask = batch.attention_mask.bool() & present[:, None]
    return F.pad(states, (0, 0, 0, pad)), F.pad(mask, (0, pad))
