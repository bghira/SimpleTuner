"""Frozen text conditioning shared during training and sampling."""

import json

import torch
import torch.nn.functional as F

SIGLIP_REPO = "fancyfeast/so400m-long"
UMT5_REPO = "google/umt5-base"
SIGLIP_LENGTH = 256
UMT5_LENGTH = 512


def _structured_caption(prompt: str) -> dict | None:
    if not prompt.lstrip().startswith("{"):
        return None
    try:
        caption = json.loads(prompt)
    except json.JSONDecodeError:
        return None
    return caption if isinstance(caption.get("high_level_description"), str) else None


def siglip_prompt(prompt: str) -> str:
    caption = _structured_caption(prompt)
    return caption["high_level_description"] if caption is not None else prompt


def _compact(caption):
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))


def _caption_variants(caption):
    """Drop bookkeeping and style details before removing whole localized subjects."""
    yield _compact(caption)
    for key in ("watermark_certainty", "inventory"):
        if key in caption:
            del caption[key]
            yield _compact(caption)
    for key in list(caption):
        if key not in ("high_level_description", "style_description", "compositional_deconstruction"):
            del caption[key]
            yield _compact(caption)

    style = caption.get("style_description")
    if isinstance(style, dict):
        for key in ("color_palette", "photo", "lighting", "aesthetics"):
            if key in style:
                del style[key]
                if not style:
                    del caption["style_description"]
                yield _compact(caption)

    composition = caption.get("compositional_deconstruction")
    if isinstance(composition, dict):
        elements = composition.get("elements")
        if isinstance(elements, list):
            if any(isinstance(element, dict) and "role" in element for element in elements):
                for element in elements:
                    if isinstance(element, dict):
                        element.pop("role", None)
                yield _compact(caption)
            while len(elements) > 1:
                elements.pop()
                yield _compact(caption)
        if "background" in composition:
            del composition["background"]
            yield _compact(caption)
    for key in ("style_description", "compositional_deconstruction"):
        if key in caption:
            del caption[key]
            yield _compact(caption)


def fit_umt5_caption(tokenizer, prompt: str, max_length: int = UMT5_LENGTH) -> str:
    """Keep complete JSON, including the tokenizer's special tokens in the budget."""
    caption = _structured_caption(prompt)
    if caption is None:
        return prompt

    def fits(text):
        return len(tokenizer(text, truncation=False, return_attention_mask=False, verbose=False)["input_ids"]) <= max_length

    if fits(prompt):
        return prompt
    for candidate in _caption_variants(caption):
        if candidate != prompt and fits(candidate):
            return candidate

    # An unusually long description can exceed the budget on its own.
    description = caption["high_level_description"]
    low, high = 0, len(description)
    best = None
    while low <= high:
        mid = (low + high) // 2
        caption["high_level_description"] = description[:mid].rstrip()
        candidate = _compact(caption)
        if fits(candidate):
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    if best is None:
        raise ValueError("UMT5 token budget cannot hold the high_level_description JSON wrapper.")
    return best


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
