"""Sample-wise routing between whole RGB denoisers."""

import math
import random

import torch
import torch.nn.functional as F
from torch import nn

from simpletuner.helpers.utils.hidden_state_buffer import HiddenStateBuffer


def group_anyflow_intervals(t, r, boundaries, *, shift, layout, step):
    """Stratify fixed experts by AnyFlow probability before applying the scheduler shift."""
    # For two ordered uniform draws, t**2 and r/t are independent uniforms.
    edges = t.new_tensor([0.0, *boundaries, 1.0])
    cdf = (edges / (shift + (1 - shift) * edges)).square()
    replicas = layout.data_parallel_size
    # Interleave two bands when there are more experts than replicas. Each
    # objective sees both bands, even when only half the rows need probes.
    groups = 2 if len(boundaries) >= replicas and len(t) >= 2 else 1
    slots = torch.arange(groups, device=t.device) * replicas + layout.data_rank
    phase = random.Random(step).random()
    quantiles = (phase + slots / (groups * replicas)).remainder(1)
    bands = torch.bucketize(quantiles, cdf[1:-1], right=True)
    band = bands[torch.arange(len(t), device=t.device) % groups]
    grouped_t = torch.lerp(cdf[band], cdf[band + 1], t.square()).sqrt()
    grouped_r = grouped_t * (r / t.clamp_min(torch.finfo(t.dtype).tiny))
    return grouped_t, grouped_r


def sample_expert_sigmas(boundaries, count, *, device, rank, replicas, step, shift, scale, offset, cosmap, near_clean):
    """Stratify data replicas by mixture mass, then sample the conditional law inside one sigma band."""
    # The rational flow shift adds log(shift) to the log odds of both base distributions.
    edges = torch.tensor(
        [0.0, *boundaries, 1.0], device=device, dtype=torch.float32 if torch.device(device).type == "mps" else torch.float64
    )
    location = scale * offset + math.log(shift)
    centered = torch.logit(edges) - location
    if scale:
        normal_cdf = torch.special.ndtr(centered / abs(scale))
    else:
        normal_cdf = (edges >= edges.new_tensor(location).sigmoid()).to(edges.dtype)
    cosine_cdf = (2 / math.pi) * torch.atan(centered.exp())
    uniform_cdf = (edges / edges[1]).clamp_max(1)
    cdf = torch.stack((normal_cdf, cosine_cdf, uniform_cdf))
    prior = edges.new_tensor([(1 - near_clean) * (1 - cosmap), (1 - near_clean) * cosmap, near_clean])
    masses = cdf.diff() * prior[:, None]
    # Rotate the stratum so a data shard is not permanently associated with one expert.
    slot = (rank + step) % replicas
    # A common fractional offset gives each band floor or ceil(replicas * mass)
    # slots when replicas use the same schedule. No cross-rank collective is needed.
    jitter = random.Random(step).random() if replicas > 1 else torch.rand((), device=device, dtype=edges.dtype)
    q = (slot + jitter) / replicas
    band = torch.searchsorted((cdf * prior[:, None]).sum(0)[1:-1].contiguous(), q, right=True)
    mass = masses.index_select(1, band.reshape(1)).flatten()
    component = torch.multinomial(mass, count, replacement=True)
    endpoints = cdf.index_select(1, torch.stack((band, band + 1)))
    u = torch.lerp(endpoints[component, 0], endpoints[component, 1], torch.rand(count, device=device, dtype=edges.dtype))
    u = u.clamp(torch.finfo(u.dtype).eps / 2, 1 - torch.finfo(u.dtype).eps / 2)
    # Metal provides erfinv but has no ndtri kernel.
    z = math.sqrt(2) * torch.erfinv(2 * u - 1) if u.device.type == "mps" else torch.special.ndtri(u)
    normal = torch.sigmoid(location + abs(scale) * z)
    cosine = torch.sigmoid(location + torch.tan(u * (math.pi / 2)).log())
    sigma = torch.where(component == 0, normal, torch.where(component == 1, cosine, edges[1] * u)).float()
    # bucketize assigns an exact boundary to its lower expert, including after conversion to FP32.
    lo, hi = edges.float().index_select(0, torch.stack((band, band + 1))).unbind()
    return sigma.clamp(torch.where(band > 0, torch.nextafter(lo, hi), lo), hi)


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

    def fixed_ids(self, sigma):
        sigma = sigma.reshape(-1).float().contiguous()
        return torch.bucketize(sigma, sigma.new_tensor(self.boundaries))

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
        band = self.fixed_ids(sigma)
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
    *,
    fixed=False,
    r_timestep=None,
    pixel_size=None,
):
    if fixed:
        routing_target = None
        if expert_ids is None:
            expert_ids = router.fixed_ids(sigma)
        first = expert_ids[0]
        if torch.all(expert_ids == first):
            return experts[int(first)](
                image,
                sigma,
                *conditioning,
                hidden_states_buffer=hidden_states_buffer,
                reference=reference,
                pixel_size=pixel_size,
                r_timestep=r_timestep,
                coarse_loops=loops,
                return_loop_predictions=intermediate,
            )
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
            r_timestep=r_timestep[rows] if r_timestep is not None else None,
            reference=reference[rows] if reference is not None else None,
            pixel_size=pixel_size[rows] if torch.is_tensor(pixel_size) else pixel_size,
            coarse_loops=loops,
            return_loop_predictions=exits,
        )

    for expert, rows in zip(experts, groups):
        if rows.numel() == 0:
            if not fixed and torch.is_grad_enabled() and expert.training:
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
