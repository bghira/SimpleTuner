"""Sample-wise routing between whole RGB denoisers."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from simpletuner.helpers.utils.hidden_state_buffer import HiddenStateBuffer


class HDiTPlusRouter(nn.Module):
    def __init__(self, boundaries, text_widths):
        super().__init__()
        if not boundaries or not all(0 < a < b <= 1 for a, b in zip(boundaries, [*boundaries[1:], 1], strict=True)):
            raise ValueError("Expert sigma boundaries must be strictly increasing inside (0, 1).")
        self.boundaries = tuple(boundaries)
        self.edge_logits = nn.Parameter(torch.tensor([math.log(x / (1 - x)) for x in boundaries]))
        self.features = nn.Linear(1 + sum(text_widths), 64)
        self.scores = nn.Linear(64, len(boundaries) + 1, bias=False)
        nn.init.zeros_(self.scores.weight)
        self.text_widths = text_widths

    def forward(self, sigma, siglip, siglip_mask, umt5, umt5_mask):
        sigma = sigma.reshape(-1).float()
        log_odds = torch.logit(sigma, eps=1e-6)[:, None]
        features = [log_odds]
        for values, mask, width in zip((siglip, umt5), (siglip_mask, umt5_mask), self.text_widths):
            if values is None:
                features.append(sigma.new_zeros(len(sigma), width))
            else:
                valid = mask.bool().unsqueeze(-1)
                pooled = values.float().masked_fill(~valid, 0).sum(1) / valid.sum(1).clamp_min(1)
                features.append(F.normalize(pooled, dim=-1) * math.sqrt(width))
        # Each adjacent pair of lines crosses exactly at its initial handoff.
        prior = F.pad((log_odds - self.edge_logits.float()).cumsum(-1), (1, 0))
        residual = self.scores(F.silu(self.features(torch.cat(features, dim=-1).to(self.features.weight))))
        logits = prior + residual.float()
        band = torch.bucketize(sigma.contiguous(), sigma.new_tensor(self.boundaries))
        distance = torch.arange(logits.shape[-1], device=sigma.device) - band[:, None]
        return logits.masked_fill(distance.abs() > 1, -torch.inf)


def route_batch(
    experts,
    router,
    image,
    sigma,
    conditioning,
    hidden_states_buffer,
    reference,
    loops,
    intermediate,
    routing_target,
    expert_ids,
):
    logits = router(sigma, *conditioning) if expert_ids is None or routing_target is not None else None
    ids = logits.argmax(-1) if expert_ids is None else expert_ids
    groups = [torch.where(ids == index)[0] for index in range(len(experts))]
    order = torch.cat(groups).argsort()
    hidden_parts = {}
    outputs = []
    idle = image.new_zeros(())

    def run(expert, rows, states=None, exits=False):
        return expert(
            image[rows],
            sigma[rows],
            *(x[rows] if x is not None else None for x in conditioning),
            hidden_states_buffer=states,
            reference=reference[rows] if reference is not None else None,
            coarse_loops=loops,
            return_loop_predictions=exits,
        )

    for expert, rows in zip(experts, groups):
        if rows.numel() == 0:
            if torch.is_grad_enabled() and expert.training:
                # DDP reduces the same parameters on ranks with different expert assignments.
                idle = idle + torch.stack([param.reshape(-1)[0] for param in expert.parameters()]).sum() * 0
            continue
        states = (
            None
            if hidden_states_buffer is None
            else HiddenStateBuffer(capture_layers=getattr(hidden_states_buffer, "capture_layers", None))
        )
        prediction = run(expert, rows, states, intermediate)
        outputs.append(prediction if intermediate else (prediction,))
        for key, value in (states or {}).items():
            hidden_parts.setdefault(key, []).append(value)
    for key, parts in hidden_parts.items():
        hidden_states_buffer[key] = torch.cat(parts)[order]
    exits = tuple(torch.cat(parts)[order] + idle for parts in zip(*outputs, strict=True))
    result = exits if intermediate else exits[-1]
    if routing_target is None:
        return result

    # Compare on the same input and target. Ties between freshly cloned experts give no preference.
    sampled = torch.rand(len(ids), device=ids.device) < 0.05
    allowed = torch.isfinite(logits) & (torch.arange(len(experts), device=ids.device) != ids[:, None])
    challenger = torch.rand_like(logits).masked_fill(~allowed, -1).argmax(-1)
    pair_loss = logits.gather(1, ids[:, None]).sum() * 0
    comparisons = image.new_zeros((), dtype=torch.float32)
    for index, expert in enumerate(experts):
        rows = torch.where(sampled & (challenger == index))[0]
        if rows.numel() == 0:
            continue
        with torch.no_grad():
            alt = run(expert, rows)
            target = routing_target[rows].float()
            # The two velocity errors have the same sigma denominator for this image.
            diff = (exits[-1][rows].float() - target).square().flatten(1).mean(1) - (alt.float() - target).square().flatten(
                1
            ).mean(1)
            wins = diff.sign()
        margin = logits[rows, index] - logits[rows, ids[rows]]
        pair_loss = pair_loss + (F.softplus(-wins * margin) * (wins != 0)).sum()
        comparisons = comparisons + (wins != 0).sum()
    return result, pair_loss / comparisons.clamp_min(1)
