"""Frozen text conditioning shared during training and sampling."""

import torch
import torch.nn.functional as F

from simpletuner.helpers.models.json_caption import prepare_text_inputs, structured_caption

SIGLIP_REPO = "fancyfeast/so400m-long"
UMT5_REPO = "google/umt5-base"
SIGLIP_LENGTH = 256
UMT5_LENGTH = 512


def siglip_prompt(prompt: str) -> str:
    caption = structured_caption(prompt)
    return caption["high_level_description"] if caption is not None else prompt


def fit_umt5_caption(tokenizer, prompt: str, max_length: int = UMT5_LENGTH) -> str:
    return prepare_text_inputs(tokenizer, prompt, max_length)


@torch.no_grad()
def encode_stream(tokenizer, encoder, prompts, max_length, *, penultimate, fit_json=False):
    def tokenize(texts):
        return tokenizer(
            texts, padding=True, truncation=True, max_length=max_length, return_attention_mask=True, return_tensors="pt"
        )

    batch = tokenize(prompts)
    if fit_json and batch.input_ids.shape[1] == max_length:
        fitted = [
            fit_umt5_caption(tokenizer, prompt, max_length) if full else prompt
            for prompt, full in zip(prompts, batch.attention_mask.all(dim=1).tolist(), strict=True)
        ]
        if fitted != list(prompts):
            batch = tokenize(fitted)
    batch = batch.to(encoder.device)
    outputs = encoder(input_ids=batch.input_ids, attention_mask=batch.attention_mask, output_hidden_states=penultimate)
    states = outputs.hidden_states[-2] if penultimate else outputs.last_hidden_state
    pad = max_length - states.shape[1]
    present = torch.tensor([bool(prompt.strip()) for prompt in prompts], device=states.device)
    mask = batch.attention_mask.bool() & present[:, None]
    return F.pad(states, (0, 0, 0, pad)), F.pad(mask, (0, pad))
