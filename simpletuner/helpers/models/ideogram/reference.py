"""Latent packing shared by Ideogram 4.6 training and validation."""

from __future__ import annotations

import torch

from simpletuner.helpers.models.ideogram.constants import (
    INPUT_IMAGE_LATENT_INDICATOR,
    MAX_REFERENCE_TOKENS,
    REFERENCE_PATCH_SIZE,
    SEQUENCE_PADDING_INDICATOR,
)
from simpletuner.helpers.models.ideogram.latent_norm import get_latent_norm


def patchify_latents(latents: torch.Tensor, patch: int) -> torch.Tensor:
    b, c, h, w = latents.shape
    if h % patch or w % patch:
        raise ValueError(f"Ideogram latent height/width must be divisible by {patch}, got {h}x{w}.")
    return (
        latents.reshape(b, c, h // patch, patch, w // patch, patch)
        .permute(0, 3, 5, 1, 2, 4)
        .reshape(b, patch * patch * c, h // patch, w // patch)
    )


def unpatchify_latents(latents: torch.Tensor, patch: int) -> torch.Tensor:
    b, c, h, w = latents.shape
    return (
        latents.reshape(b, patch, patch, c // (patch * patch), h, w)
        .permute(0, 3, 4, 1, 5, 2)
        .reshape(b, c // (patch * patch), h * patch, w * patch)
    )


def normalize_v46_latents(latents: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
    shift, scale = (stat.to(device=latents.device).view(1, -1, 1, 1) for stat in get_latent_norm())
    latents = latents.float()
    return latents * scale + shift if inverse else (latents - shift) / scale


def pack_reference_batch(
    references: list[list[torch.Tensor]], *, patch: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Pack normalized (C, H, W) cache tensors into padded 4x4 reference tokens."""
    if not any(references):
        return None

    reference_groups = []
    lengths = []
    for images in references:
        tokens, positions = [], []
        start = 0
        for image in images:
            raw_grid = unpatchify_latents(image.unsqueeze(0).to(device), patch)
            packed = patchify_latents(raw_grid, REFERENCE_PATCH_SIZE)
            _, channels, height, width = packed.shape
            tokens.append(packed.flatten(2).transpose(1, 2)[0])
            rows, cols = torch.meshgrid(
                torch.arange(height, device=device),
                torch.arange(width, device=device),
                indexing="ij",
            )
            positions.append(torch.stack((torch.zeros_like(rows), rows, cols), dim=-1).reshape(-1, 3) + start)
            # The next image starts after this grid, with one position for its vision-start token.
            start += max(height, width) + 1
        reference_groups.append((tokens, positions))
        lengths.append(sum(token.shape[0] for token in tokens))

    max_length = max(lengths)
    if max_length > MAX_REFERENCE_TOKENS:
        raise ValueError(f"Ideogram 4.6 supports at most {MAX_REFERENCE_TOKENS} reference tokens per sample.")
    example = next(tokens[0] for tokens, _ in reference_groups if tokens)
    latents = example.new_zeros(len(references), max_length, example.shape[-1])
    ids = torch.zeros(len(references), max_length, 3, dtype=torch.long, device=device)
    mask = torch.zeros(len(references), max_length, dtype=torch.bool, device=device)
    for index, ((tokens, positions), length) in enumerate(zip(reference_groups, lengths, strict=True)):
        if length:
            latents[index, :length] = torch.cat(tokens)
            ids[index, :length] = torch.cat(positions)
            mask[index, :length] = True
    return latents, ids, mask


def insert_reference_tokens(
    inputs: dict,
    text_tokens: int,
    reference_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[dict, int]:
    """Insert clean reference tokens between text and the noisy output image."""
    latents, relative_ids, valid = reference_batch
    ref_tokens = latents.shape[1]
    text_lengths = (inputs["segment_ids"][:, :text_tokens] == 1).sum(dim=1)
    ref_ids = relative_ids + text_lengths[:, None, None]
    ref_segments = torch.where(valid, 1, SEQUENCE_PADDING_INDICATOR)
    ref_indicator = torch.where(valid, INPUT_IMAGE_LATENT_INDICATOR, SEQUENCE_PADDING_INDICATOR)

    updated = dict(inputs)
    for name, ref in (
        ("position_ids", ref_ids),
        ("segment_ids", ref_segments),
        ("indicator", ref_indicator),
    ):
        value = inputs[name]
        updated[name] = torch.cat((value[:, :text_tokens], ref, value[:, text_tokens:]), dim=1)
    image_tokens = inputs["segment_ids"].shape[1] - text_tokens
    updated["ref_latents"] = torch.cat(
        (
            latents.new_zeros(latents.shape[0], text_tokens, latents.shape[-1]),
            latents,
            latents.new_zeros(latents.shape[0], image_tokens, latents.shape[-1]),
        ),
        dim=1,
    )
    return updated, ref_tokens
