import inspect
import math
import re
from typing import List, Optional, Union

import torch
from torch.distributions.beta import Beta

from simpletuner.helpers.models.json_caption import fit_json_caption


def pack_latents(latents, batch_size, num_channels_latents, height, width):
    """
    Pack 2x2 latent patches along the sequence dimension.
    """
    latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    latents = latents.reshape(batch_size, (height // 2) * (width // 2), num_channels_latents * 4)
    return latents


def unpack_latents(latents, height, width, vae_scale_factor):
    """
    Unpack sequence latents back to spatial layout.
    """
    batch_size, _, channels = latents.shape
    height = height // vae_scale_factor
    width = width // vae_scale_factor
    latents = latents.view(batch_size, height, width, channels // 4, 2, 2)
    latents = latents.permute(0, 3, 1, 4, 2, 5)
    return latents.reshape(batch_size, channels // 4, height * 2, width * 2)


def split_quotation(prompt: str, quote_pairs=None):
    """
    Split a string into quoted and unquoted segments.
    """
    word_internal_quote_pattern = re.compile(r"[a-zA-Z]+'[a-zA-Z]+")
    matches_word_internal_quote_pattern = word_internal_quote_pattern.findall(prompt)
    mapping_word_internal_quote = []

    for i, word_src in enumerate(set(matches_word_internal_quote_pattern)):
        word_tgt = f"longcat_$##{i}##$_longcat"
        prompt = prompt.replace(word_src, word_tgt)
        mapping_word_internal_quote.append([word_src, word_tgt])

    if quote_pairs is None:
        quote_pairs = [("'", "'"), ('"', '"'), ("‘", "’"), ("“", "”")]
        quotes = ["'", '"', "‘", "’", "“", "”"]
        for q1 in quotes:
            for q2 in quotes:
                if (q1, q2) not in quote_pairs:
                    quote_pairs.append((q1, q2))

    pattern = "|".join([re.escape(q1) + r"[^" + re.escape(q1 + q2) + r"]*?" + re.escape(q2) for q1, q2 in quote_pairs])

    parts = re.split(f"({pattern})", prompt)
    result = []
    for part in parts:
        for word_src, word_tgt in mapping_word_internal_quote:
            part = part.replace(word_tgt, word_src)
        if re.match(pattern, part):
            if len(part):
                result.append((part, True))
        else:
            if len(part):
                result.append((part, False))
    return result


def tokenize_prompt(tokenizer, prompt, max_length):
    """LongCat tokenizes quoted text character by character before adding the template."""
    if prompt.startswith('"') and prompt.endswith('"'):
        prompt = prompt.strip('"')

    def tokenize(text):
        ids = []
        for part, quoted in split_quotation(text):
            for piece in part if quoted else [part]:
                ids.extend(tokenizer(piece, add_special_tokens=False)["input_ids"])
        return ids

    fitted = fit_json_caption(prompt, max_length, lambda text: len(tokenize(text)))
    return tokenizer.pad(
        {"input_ids": [tokenize(fitted)[:max_length]]},
        max_length=max_length,
        padding="max_length",
        return_attention_mask=True,
        return_tensors="pt",
    )


def prepare_pos_ids(modality_id=0, type="text", start=(0, 0), num_token=None, height=None, width=None):
    if type == "text":
        assert num_token
        if height or width:
            raise ValueError('Height/width should not be provided for type="text".')
        pos_ids = torch.zeros(num_token, 3)
        pos_ids[..., 0] = modality_id
        pos_ids[..., 1] = torch.arange(num_token) + start[0]
        pos_ids[..., 2] = torch.arange(num_token) + start[1]
    elif type == "image":
        assert height and width
        pos_ids = torch.zeros(height, width, 3)
        pos_ids[..., 0] = modality_id
        pos_ids[..., 1] = pos_ids[..., 1] + torch.arange(height)[:, None] + start[0]
        pos_ids[..., 2] = pos_ids[..., 2] + torch.arange(width)[None, :] + start[1]
        pos_ids = pos_ids.reshape(height * width, 3)
    else:
        raise KeyError(f"Unknown type {type}, only support 'text' or 'image'.")
    return pos_ids


def calculate_shift(
    image_seq_len,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


def retrieve_timesteps(
    scheduler,
    num_inference_steps: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    timesteps: Optional[List[int]] = None,
    sigmas: Optional[List[float]] = None,
    **kwargs,
):
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed.")
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_timesteps:
            raise ValueError(
                f"The scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom timestep schedules."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accept_sigmas:
            raise ValueError(
                f"The scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom sigma schedules."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps


def optimized_scale(positive_flat: torch.Tensor, negative_flat: torch.Tensor):
    dot_product = torch.sum(positive_flat * negative_flat, dim=1, keepdim=True)
    squared_norm = torch.sum(negative_flat**2, dim=1, keepdim=True) + 1e-8
    return dot_product / squared_norm


def sample_flow_sigmas(
    batch_size: int,
    device: torch.device,
    use_uniform_schedule: bool = False,
    use_beta_schedule: bool = False,
    flow_beta_schedule_alpha: float = 0.5,
    flow_beta_schedule_beta: float = 0.5,
):
    if use_uniform_schedule:
        sigmas = torch.rand((batch_size,), device=device)
    elif use_beta_schedule:
        beta_dist = Beta(flow_beta_schedule_alpha, flow_beta_schedule_beta)
        sigmas = beta_dist.sample((batch_size,)).to(device=device)
    else:
        sigmas = torch.sigmoid(torch.randn((batch_size,), device=device))
    timesteps = sigmas * 1000.0
    return sigmas, timesteps
