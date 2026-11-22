"""An RGB hourglass with local image attention and dual-encoder text conditioning."""

import torch
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from diffusers.models.modeling_utils import ModelMixin
from mup import MuReadout, set_base_shapes
from torch import nn

from simpletuner.helpers.training.kohaku_fa_cute import neighborhood_attention

HEAD_DIM = 64
SIGLIP_WIDTH = 1152
UMT5_WIDTH = 768


def _patchify(image, patch):
    batch, channels, height, width = image.shape
    return (
        image.reshape(batch, channels, height // patch, patch, width // patch, patch)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(batch, (height // patch) * (width // patch), patch * patch * channels)
    )


def _unpatchify(tokens, height, width, patch):
    batch, _, features = tokens.shape
    return (
        tokens.reshape(batch, height, width, patch, patch, features // (patch * patch))
        .permute(0, 5, 1, 3, 2, 4)
        .reshape(batch, features // (patch * patch), height * patch, width * patch)
    )


def _rotary(height, width, device):
    row, col = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    positions = torch.stack((row.flatten(), col.flatten()), dim=-1)
    frequencies = 10000 ** (-torch.arange(0, HEAD_DIM // 2, 2, device=device, dtype=torch.float32) / (HEAD_DIM // 2))
    phase = (positions[..., None] * frequencies).flatten(-2)
    return phase.cos(), phase.sin()


def _rotate(value, rotary):
    cos, sin = rotary
    real, imag = value.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1).flatten(-2).to(value.dtype)


class HDiTPlusAttention(nn.Module):
    def __init__(self, width, context_width=None):
        super().__init__()
        self.to_q = nn.Linear(width, width, bias=False)
        self.to_k = nn.Linear(context_width or width, width, bias=False)
        self.to_v = nn.Linear(context_width or width, width, bias=False)
        self.to_out = nn.Linear(width, width, bias=False)
        self.q_norm = nn.RMSNorm(HEAD_DIM)
        self.k_norm = nn.RMSNorm(HEAD_DIM)

    def _heads(self, value):
        return value.unflatten(-1, (-1, HEAD_DIM)).transpose(1, 2)

    def forward(self, hidden, context, *, rotary=None, mask=None, grid=None, window=None):
        v = self._heads(self.to_v(context))
        q = self.q_norm(self._heads(self.to_q(hidden))).to(v.dtype)
        k = self.k_norm(self._heads(self.to_k(context))).to(v.dtype)
        if rotary is not None:
            q, k = _rotate(q, rotary), _rotate(k, rotary)
        if window is not None:
            kernel_dtype = v.dtype if v.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
            output = neighborhood_attention(
                q.to(kernel_dtype), k.to(kernel_dtype), v.to(kernel_dtype), spatial_shape=grid, window_size=window
            ).to(v.dtype)
        else:
            output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=HEAD_DIM**-0.5)
        return self.to_out(output.transpose(1, 2).flatten(2))


class HDiTPlusBlock(nn.Module):
    def __init__(self, width, time_width, *, window=None, text_width=None):
        super().__init__()
        self.window = window
        self.attention_norm = nn.RMSNorm(width)
        self.attention_modulation = nn.Linear(time_width, width, bias=False)
        self.attention = HDiTPlusAttention(width)
        self.text_norm = nn.RMSNorm(width) if text_width is not None else None
        self.text_attention = HDiTPlusAttention(width, text_width) if text_width is not None else None
        self.mlp_norm = nn.RMSNorm(width)
        self.mlp_modulation = nn.Linear(time_width, width, bias=False)
        self.mlp_in = nn.Linear(width, 6 * width, bias=False)
        self.mlp_out = nn.Linear(3 * width, width, bias=False)

    def forward(self, hidden, time, rotary, grid, context=None, mask=None):
        normalized = self.attention_norm(hidden) * (1 + self.attention_modulation(time)[:, None])
        hidden = hidden + self.attention(normalized, normalized, rotary=rotary, grid=grid, window=self.window)
        if self.text_attention is not None:
            hidden = hidden + self.text_attention(self.text_norm(hidden), context, mask=mask)
        normalized = self.mlp_norm(hidden) * (1 + self.mlp_modulation(time)[:, None])
        signal, gate = self.mlp_in(normalized).chunk(2, dim=-1)
        return hidden + self.mlp_out(signal * F.gelu(gate, approximate="tanh"))


class HDiTPlusTransformer2DModel(ModelMixin, ConfigMixin):
    _repeated_blocks = ["HDiTPlusBlock"]
    _no_split_modules = ["HDiTPlusBlock"]
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        width_multiplier: int = 2,
        patch_size: int = 4,
        local_depth: int = 2,
        coarse_depth: int = 8,
        text_attention_interval: int | None = None,
        window_size: int = 5,
    ):
        super().__init__()
        if width_multiplier < 1 or patch_size < 1 or local_depth < 1 or window_size < 1:
            raise ValueError("HDiT+ width, patch size, local depth and window size must be positive.")
        if text_attention_interval is not None and not 1 <= text_attention_interval <= coarse_depth:
            raise ValueError("HDiT+ text attention interval must be between one and the coarse depth.")
        local_width, width, time_width = (value * width_multiplier for value in (64, 256, 192))
        self.local_width = local_width
        self.width = width
        rgb_width = 3 * patch_size**2
        self.patch_in = nn.Linear(rgb_width, local_width, bias=False)
        self.time_proj = Timesteps(192, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_embed = TimestepEmbedding(192, time_width)
        # An explicit interval identifies the original coarse-only checkpoints.
        local_text_width = width if text_attention_interval is None else None
        self.encoder = nn.ModuleList(
            HDiTPlusBlock(local_width, time_width, window=window_size, text_width=local_text_width)
            for _ in range(local_depth)
        )
        self.merge = nn.Linear(4 * local_width, width, bias=False)
        self.siglip_proj = nn.Linear(SIGLIP_WIDTH, width, bias=False)
        self.umt5_proj = nn.Linear(UMT5_WIDTH, width, bias=False)
        self.null_text = nn.Parameter(torch.zeros(width))
        self.coarse = nn.ModuleList(
            HDiTPlusBlock(width, time_width, text_width=width if (index + 1) % (text_attention_interval or 1) == 0 else None)
            for index in range(coarse_depth)
        )
        self.split = nn.Linear(width, 4 * local_width, bias=False)
        self.skip = nn.Parameter(torch.zeros(()))
        self.decoder = nn.ModuleList(
            HDiTPlusBlock(local_width, time_width, window=window_size, text_width=local_text_width)
            for _ in range(local_depth)
        )
        self.norm_out = nn.RMSNorm(local_width)
        self.rgb_out = MuReadout(local_width, rgb_width, bias=False, readout_zero_init=True)
        self.gradient_checkpointing = False
        if not self.patch_in.weight.is_meta:
            self.set_mup_shapes(rescale_params=True)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        result = super().from_pretrained(*args, **kwargs)
        model = result[0] if isinstance(result, tuple) else result
        model.set_mup_shapes(rescale_params=False)
        return result

    def set_mup_shapes(self, *, rescale_params):
        shape_keys = ("patch_size", "local_depth", "coarse_depth", "text_attention_interval", "window_size")
        config = {key: self.config[key] for key in shape_keys}
        with torch.device("meta"):
            base = type(self)(**config, width_multiplier=1)
            delta = type(self)(**config, width_multiplier=2)
        set_base_shapes(self, base, delta=delta, rescale_params=rescale_params)

    def _context(self, hidden, siglip, siglip_mask, umt5, umt5_mask):
        streams, masks = [], []
        for embeddings, mask, projection in (
            (siglip, siglip_mask, self.siglip_proj),
            (umt5, umt5_mask, self.umt5_proj),
        ):
            if (embeddings is None) != (mask is None):
                raise ValueError("Each HDiT+ text stream requires both embeddings and an attention mask.")
            if embeddings is not None:
                projected = projection(embeddings.to(hidden))
                masks.append(mask.to(device=hidden.device, dtype=torch.bool))
                streams.append(projected.masked_fill(~masks[-1][..., None], 0))
        if not streams:
            return self.null_text.to(hidden).expand(hidden.shape[0], 1, -1), None
        context = torch.cat(streams, dim=1)
        mask = torch.cat(masks, dim=1)
        empty = ~mask.any(dim=1, keepdim=True)
        first = torch.where(empty[..., None], self.null_text.to(hidden), context[:, :1])
        context = torch.cat((first, context[:, 1:]), dim=1)
        mask = torch.cat((mask[:, :1] | empty, mask[:, 1:]), dim=1)
        return context, mask[:, None, None, :]

    def _block(self, block, *args):
        if self.gradient_checkpointing and torch.is_grad_enabled():
            return self._gradient_checkpointing_func(block, *args)
        return block(*args)

    def forward(self, image, sigma, siglip=None, siglip_mask=None, umt5=None, umt5_mask=None, hidden_states_buffer=None):
        patch = self.config.patch_size
        height, width = image.shape[-2:]
        if height % (2 * patch) or width % (2 * patch):
            raise ValueError(f"HDiT+ image dimensions must be divisible by {2 * patch}.")
        height, width = height // patch, width // patch
        if min(height, width) < self.config.window_size:
            raise ValueError("HDiT+ image is too small for its local attention window.")
        hidden = self.patch_in(_patchify(image, patch))
        time = self.time_embed(self.time_proj(sigma.reshape(-1).float() * 1000).to(hidden))
        fine_grid = (height, width)
        fine_rotary = _rotary(*fine_grid, image.device)
        context, mask = self._context(hidden, siglip, siglip_mask, umt5, umt5_mask)
        for block in self.encoder:
            hidden = self._block(block, hidden, time, fine_rotary, fine_grid, context, mask)
        skip = hidden

        hidden = self.merge(_patchify(hidden.transpose(1, 2).reshape(image.shape[0], self.local_width, height, width), 2))
        coarse_grid = (height // 2, width // 2)
        coarse_rotary = _rotary(*coarse_grid, image.device)
        for index, block in enumerate(self.coarse):
            hidden = self._block(block, hidden, time, coarse_rotary, coarse_grid, context, mask)
            if hidden_states_buffer is not None:
                hidden_states_buffer[f"layer_{index}"] = hidden

        hidden = _unpatchify(self.split(hidden), *coarse_grid, 2).flatten(2).transpose(1, 2)
        hidden = torch.lerp(hidden, skip, self.skip.sigmoid().to(hidden.dtype))
        for block in self.decoder:
            hidden = self._block(block, hidden, time, fine_rotary, fine_grid, context, mask)
        return _unpatchify(self.rgb_out(self.norm_out(hidden)), height, width, patch)

    @staticmethod
    def velocity(image, clean, sigma):
        # The scheduler uses sigma=1 for noise and sigma=0 for RGB.
        return (image.float() - clean.float()) / sigma.float().reshape(-1, 1, 1, 1).clamp_min(0.05)
