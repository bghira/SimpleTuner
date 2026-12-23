"""Fit structured JSON captions before an encoder truncates its input."""

import json
from collections.abc import Callable


def structured_caption(prompt: str | None) -> dict | None:
    if not isinstance(prompt, str) or not prompt.lstrip().startswith("{"):
        return None
    try:
        caption = json.loads(prompt)
    except json.JSONDecodeError:
        return None
    return caption if isinstance(caption.get("high_level_description"), str) else None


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


def fit_json_caption(prompt: str, max_length: int, token_count: Callable[[str], int]) -> str:
    """Fit a structured caption using the encoder's complete, untruncated input length."""
    caption = structured_caption(prompt)
    if caption is None or token_count(prompt) <= max_length:
        return prompt
    for candidate in _caption_variants(caption):
        if candidate != prompt and token_count(candidate) <= max_length:
            return candidate

    # An unusually long description can exceed the budget on its own.
    description = caption["high_level_description"]
    low, high = 0, len(description)
    best = None
    while low <= high:
        mid = (low + high) // 2
        caption["high_level_description"] = description[:mid].rstrip()
        candidate = _compact(caption)
        if token_count(candidate) <= max_length:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    if best is None:
        raise ValueError(
            f"The {max_length}-token budget cannot hold the high_level_description JSON wrapper and prompt template."
        )
    return best


def prepare_text_inputs(
    tokenizer, prompts, max_length: int | None, *, render: Callable[[str], str] = str, add_special_tokens=True
):
    """Render one prompt or a batch, budgeting for the exact template and special tokens."""

    def token_count(text):
        return len(
            tokenizer(render(text), add_special_tokens=add_special_tokens, truncation=False, verbose=False)["input_ids"]
        )

    def prepare(text):
        if max_length is None and structured_caption(text) is None:
            return render(text)
        limit = tokenizer.model_max_length if max_length is None else max_length
        return render(fit_json_caption(text, limit, token_count))

    if isinstance(prompts, str):
        return prepare(prompts)
    return [prepare(text) for text in prompts]


def prepare_chat_input(processor, prompt, max_length, messages, *, add_generation_prompt=False):
    """Measure processors that render and tokenize a conversation in one call."""

    def token_count(text):
        tokens = processor.apply_chat_template(
            [messages(text)],
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        return tokens["input_ids"].shape[-1]

    return messages(fit_json_caption(prompt, max_length, token_count))


def prepare_qwen_inputs(tokenizer, prompts, max_length, *, enable_thinking, prefix=""):
    def render(text):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prefix + text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    return prepare_text_inputs(tokenizer, prompts, max_length, render=render)


def prepare_multimodal_input(processor, prompt, images, max_length, render):
    """Measure image placeholder expansion once, then vary only the text."""
    if structured_caption(prompt) is None:
        return render(prompt)
    text = render(prompt)
    inputs = processor(text=[text], images=images, truncation=False, return_tensors="pt")
    expanded = inputs["input_ids"].shape[-1]
    if expanded <= max_length:
        return text
    image_overhead = expanded - len(processor.tokenizer(text, truncation=False)["input_ids"])
    return prepare_text_inputs(processor.tokenizer, prompt, max_length - image_overhead, render=render)
