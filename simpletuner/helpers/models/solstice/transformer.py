# Copyright 2026 ThalisAI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from model.py in https://huggingface.co/ThalisAI/solstice-62m-pixel-art
# Changes: only the options used by the Solstice 62M base model are kept.

import torch
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import PeftAdapterMixin
from diffusers.models.modeling_utils import ModelMixin
from torch import Tensor, nn


class SolsticeRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, affine: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if affine else None

    def forward(self, x: Tensor) -> Tensor:
        y = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)
        return y * self.weight if self.weight is not None else y


class SolsticeRotaryEmbedding(nn.Module):
    """2D rotary embedding: the first half of each head encodes the row, the second half the column."""

    def __init__(self, size: int, head_dim: int, theta: float = 10000.0):
        super().__init__()
        num_freqs = head_dim // 4
        freqs = 1.0 / (theta ** (torch.arange(num_freqs, dtype=torch.float64) / num_freqs))
        angles = torch.outer(torch.arange(size, dtype=torch.float64), freqs)
        rows = angles.repeat_interleave(size, dim=0)
        cols = angles.repeat(size, 1)
        self.register_buffer("cos_row", rows.cos().float(), persistent=False)
        self.register_buffer("sin_row", rows.sin().float(), persistent=False)
        self.register_buffer("cos_col", cols.cos().float(), persistent=False)
        self.register_buffer("sin_col", cols.sin().float(), persistent=False)

    @staticmethod
    def _rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        a, b = x.chunk(2, -1)
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)

    def forward(self, x: Tensor) -> Tensor:
        row, col = x.chunk(2, -1)
        return torch.cat(
            [
                self._rotate(row, self.cos_row, self.sin_row),
                self._rotate(col, self.cos_col, self.sin_col),
            ],
            -1,
        )


class SolsticeSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = SolsticeRMSNorm(dim // heads)
        self.k_norm = SolsticeRMSNorm(dim // heads)

    def forward(self, x: Tensor, rope: SolsticeRotaryEmbedding) -> Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = rope(self.q_norm(q)), rope(self.k_norm(k))
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))


class SolsticeCrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = SolsticeRMSNorm(dim // heads)
        self.k_norm = SolsticeRMSNorm(dim // heads)

    def forward(self, x: Tensor, context: Tensor, mask: Tensor) -> Tensor:
        b, n, d = x.shape
        q = self.q_norm(self.q(x).view(b, n, self.heads, -1).transpose(1, 2))
        k = self.k_norm(self.k(context).view(b, context.shape[1], self.heads, -1).transpose(1, 2))
        v = self.v(context).view(b, context.shape[1], self.heads, -1).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


class SolsticeSwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden_dim)
        self.w3 = nn.Linear(hidden_dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.w12(x).chunk(2, -1)
        return self.w3(F.silu(a) * b)


class SolsticeTransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.ada = nn.Linear(cond_dim, 6 * dim)
        self.norm_in = SolsticeRMSNorm(dim, affine=False)
        self.norm_mlp = SolsticeRMSNorm(dim, affine=False)
        self.cross_norm = SolsticeRMSNorm(dim)
        self.self_attn = SolsticeSelfAttention(dim, heads)
        self.cross_attn = SolsticeCrossAttention(dim, heads)
        self.mlp = SolsticeSwiGLU(dim, hidden_dim)
        self.cross_gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor, cond: Tensor, rope: SolsticeRotaryEmbedding, context: Tensor, mask: Tensor) -> Tensor:
        shift_1, scale_1, gate_1, shift_2, scale_2, gate_2 = self.ada(cond).unsqueeze(1).chunk(6, -1)
        x = x + gate_1 * self.self_attn(self.norm_in(x) * (1 + scale_1) + shift_1, rope)
        x = x + self.cross_gate * self.cross_attn(self.cross_norm(x), context, mask)
        return x + gate_2 * self.mlp(self.norm_mlp(x) * (1 + scale_2) + shift_2)


class SolsticeResBlock(nn.Module):
    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.GroupNorm(8, dim)
        self.ada = nn.Linear(cond_dim, 2 * dim)
        self.conv = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        scale, shift = self.ada(cond)[:, :, None, None].chunk(2, 1)
        return x + self.conv(F.silu(self.norm(x) * (1 + scale) + shift))


class SolsticeUpsample(nn.Conv2d):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__(in_dim, out_dim, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(F.interpolate(x, scale_factor=2, mode="nearest"))


def _timestep_embedding(timestep: Tensor, dim: int = 256, max_period: float = 10000.0) -> Tensor:
    half = dim // 2
    freqs = 1.0 / (max_period ** (torch.arange(half, device=timestep.device, dtype=torch.float32) / half))
    angles = timestep.float()[:, None] * freqs[None]
    return torch.cat([angles.cos(), angles.sin()], -1)


class SolsticeTransformer2DModel(ModelMixin, ConfigMixin, PeftAdapterMixin):
    """Pixel-space flow model for 32x32 RGBA sprites: a U-shaped DiT over 16x16 and 8x8 tokens, with two attention
    blocks over the full 32x32 grid. The bottleneck and the decoder run several times with shared weights."""

    _repeated_blocks = ["SolsticeTransformerBlock"]
    _no_split_modules = ["SolsticeTransformerBlock"]

    @register_to_config
    def __init__(
        self,
        text_dim: int = 2304,
        cond_dim: int = 384,
        outer_blocks: int = 4,
        core_blocks: int = 8,
        pix_depth: int = 2,
        outer_dim: int = 384,
        core_dim: int = 384,
        outer_heads: int = 6,
        core_heads: int = 6,
        pix_heads: int = 4,
        outer_hidden: int = 1152,
        core_hidden: int = 1024,
        pix_hidden: int = 384,
        stem: int = 128,
        channels: int = 4,
        core_loops: int = 3,
        dec_loops: int = 2,
    ):
        super().__init__()
        self.time_mlp = nn.Sequential(nn.Linear(256, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.pool_mlp = nn.Sequential(nn.Linear(text_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.pool_norm = SolsticeRMSNorm(text_dim)
        self.text_norm = SolsticeRMSNorm(text_dim)
        self.text_proj_outer = nn.Linear(text_dim, outer_dim)
        self.text_proj_inner = nn.Linear(text_dim, core_dim)
        self.text_proj_pix = nn.Linear(text_dim, stem)

        self.stem_conv = nn.Conv2d(2 * channels, stem, 3, padding=1)
        self.stem_blocks = nn.ModuleList([SolsticeResBlock(stem, cond_dim) for _ in range(2)])
        self.down_32 = nn.Conv2d(stem, outer_dim, 2, stride=2)
        self.rope_16 = SolsticeRotaryEmbedding(16, outer_dim // outer_heads)
        self.outer_encoder = nn.ModuleList(
            [SolsticeTransformerBlock(outer_dim, outer_heads, outer_hidden, cond_dim) for _ in range(outer_blocks)]
        )

        self.down_16 = nn.Conv2d(outer_dim, core_dim, 2, stride=2)
        self.rope_8 = SolsticeRotaryEmbedding(8, core_dim // core_heads)
        self.bottleneck = nn.ModuleList(
            [SolsticeTransformerBlock(core_dim, core_heads, core_hidden, cond_dim) for _ in range(core_blocks)]
        )
        self.loop_emb = nn.Embedding(core_loops, cond_dim)

        self.up_16 = SolsticeUpsample(core_dim, outer_dim)
        self.fuse_16 = nn.Conv2d(2 * outer_dim, outer_dim, 1)
        self.outer_decoder = nn.ModuleList(
            [SolsticeTransformerBlock(outer_dim, outer_heads, outer_hidden, cond_dim) for _ in range(outer_blocks)]
        )
        self.dec_loop_emb = nn.Embedding(dec_loops, cond_dim)

        self.up_32 = SolsticeUpsample(outer_dim, stem)
        self.fuse_32 = nn.Conv2d(2 * stem, stem, 1)
        self.out_blocks = nn.ModuleList([SolsticeResBlock(stem, cond_dim) for _ in range(2)])
        self.rope_32 = SolsticeRotaryEmbedding(32, stem // pix_heads)
        self.pix_blocks = nn.ModuleList(
            [SolsticeTransformerBlock(stem, pix_heads, pix_hidden, cond_dim) for _ in range(pix_depth)]
        )
        self.out_norm = nn.GroupNorm(8, stem)
        self.out_conv = nn.Conv2d(stem, channels, 3, padding=1)

    @staticmethod
    def _to_tokens(x: Tensor) -> Tensor:
        return x.flatten(2).transpose(1, 2)

    @staticmethod
    def _to_image(x: Tensor, size: int) -> Tensor:
        return x.transpose(1, 2).reshape(x.shape[0], -1, size, size)

    def forward(
        self,
        sample: Tensor,
        timestep: Tensor,
        encoder_hidden_states: Tensor,
        encoder_attention_mask: Tensor,
        pooled_projections: Tensor,
        self_condition: Tensor | None = None,
    ) -> Tensor:
        """
        Predicts the flow (noise - image).

        Args:
            sample: noisy images [B, 4, 32, 32]
            timestep: noise level in [0, 1], 1 is pure noise
            encoder_hidden_states: text encoder states [B, T, C], zero at the padding
            encoder_attention_mask: boolean mask [B, T]
            pooled_projections: masked mean of the text encoder states [B, C]
            self_condition: estimate of the clean images from an earlier prediction, or None
        """
        if self_condition is None:
            self_condition = torch.zeros_like(sample)
        mask = encoder_attention_mask.bool().clone()
        mask[:, 0] = True

        cond = self.time_mlp(_timestep_embedding(timestep).to(sample.dtype))
        cond = cond + self.pool_mlp(self.pool_norm(pooled_projections))
        text = self.text_norm(encoder_hidden_states)
        text_outer, text_inner, text_pix = self.text_proj_outer(text), self.text_proj_inner(text), self.text_proj_pix(text)

        h = self.stem_conv(torch.cat([sample, self_condition.to(sample.dtype)], 1))
        for block in self.stem_blocks:
            h = block(h, cond)
        skip_32 = h

        h = self._to_tokens(self.down_32(h))
        for block in self.outer_encoder:
            h = block(h, cond, self.rope_16, text_outer, mask)
        skip_16 = self._to_image(h, 16)

        h = self._to_tokens(self.down_16(skip_16))
        for loop_emb in self.loop_emb.weight:
            for block in self.bottleneck:
                h = block(h, cond + loop_emb, self.rope_8, text_inner, mask)

        h = self.up_16(self._to_image(h, 8))
        h = self._to_tokens(self.fuse_16(torch.cat([h, skip_16], 1)))
        for loop_emb in self.dec_loop_emb.weight:
            for block in self.outer_decoder:
                h = block(h, cond + loop_emb, self.rope_16, text_outer, mask)

        h = self.up_32(self._to_image(h, 16))
        h = self._to_tokens(self.fuse_32(torch.cat([h, skip_32], 1)))
        for block in self.pix_blocks:
            h = block(h, cond, self.rope_32, text_pix, mask)
        h = self._to_image(h, 32)

        for block in self.out_blocks:
            h = block(h, cond)
        predicted_image = self.out_conv(F.silu(self.out_norm(h)))

        # the head predicts the clean image; convert to flow, with a floor on t to keep the division bounded
        sigma = timestep.float().clamp(min=0.05).to(predicted_image.dtype)[:, None, None, None]
        return (sample - predicted_image) / sigma
