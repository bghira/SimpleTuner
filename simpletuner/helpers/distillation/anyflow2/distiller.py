"""Distributional trajectory regression for flow-matching models."""

import copy
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from accelerate.utils import DistributedType
from diffusers.utils.torch_utils import is_compiled_module
from safetensors import safe_open
from torch.distributed.tensor import DTensor, distribute_tensor
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils._pytree import tree_map

from simpletuner.helpers.data_backend.dataset_types import DatasetType
from simpletuner.helpers.distillation.anyflow.distiller import AnyFlowDistiller
from simpletuner.helpers.distillation.common import DistillationBase
from simpletuner.helpers.distillation.registry import DistillationRegistry
from simpletuner.helpers.models.anyflow2 import (
    NativeIntervalProjection,
    install_native_projections,
    native_interval,
    uses_wan_t2v_readout,
)
from simpletuner.helpers.training.grounding.types import GroundingBatch
from simpletuner.helpers.training.state_tracker import StateTracker

from .scheduler import AnyFlow2EulerScheduler, NativeAnyFlow2EulerScheduler, raw_schedule, shift_time


def _positive_integer(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def basis_settings(options, family):
    count = options.get("num_horizon_basis", 128)
    if not _positive_integer(count):
        raise ValueError("num_horizon_basis must be a positive integer.")
    return count, float(options.get("shift", {"wan": 10.0, "anima": 3.0, "minimaxh3": 12.0}.get(family, 1.0)))


def expand_time(value, latent):
    return value.reshape(-1, *([1] * (latent.ndim - 1)))


def query_intervals(*pairs):
    return torch.stack([torch.stack(pair, dim=-1) for pair in pairs], dim=1).unsqueeze(1)


class RolloutState(NamedTuple):
    latents: torch.Tensor
    conditioning: dict
    raw_start: torch.Tensor
    raw_end: torch.Tensor
    key: tuple[str, int, str | None, int | tuple[int, ...]]
    index: int


class AnyFlow2Distiller(DistillationBase):
    fake_adapter = "anyflow2_fake"

    @classmethod
    def training_batch_requirements(cls, config):
        return {"unconditional_text_embeddings"} if config.get("guidance_scale", 1.0) > 1 else set()

    @classmethod
    def prepare_model_for_adapter(cls, model, config):
        family = model.config.model_family
        if model.config.model_type != "lora" or model.config.lora_type != "standard":
            raise ValueError("AnyFlow 2 requires standard PEFT LoRA.")
        if getattr(model.accelerator, "distributed_type", None) == DistributedType.DEEPSPEED:
            raise ValueError("AnyFlow 2 uses two independent optimizers and does not support a DeepSpeed optimizer engine.")
        if (getattr(model.config, "context_parallel_size", None) or 1) > 1:
            raise ValueError("AnyFlow 2 requires complete patch sequences on each data-parallel rank.")
        if getattr(model.config, "fsdp_enable", False) and getattr(model.config, "fsdp_version", 2) == 1:
            raise ValueError("AnyFlow 2 requires individually addressable PEFT adapter parameters under FSDP.")
        if "stage" in config or "deltatime_type" in config:
            raise ValueError("AnyFlow 2 uses a continuous horizon head. Remove the v1 stage/interval embedding options.")
        init_lora = getattr(model.config, "init_lora", None)
        if init_lora and Path(init_lora).is_file():
            with safe_open(init_lora, framework="pt", device="cpu") as handle:
                saved = json.loads((handle.metadata() or {}).get("anyflow2", "null"))
            if saved and saved.get("flavour") and saved["flavour"] != getattr(model.config, "model_flavour", None):
                raise ValueError("init_lora requires the model flavour recorded in the AnyFlow 2 adapter.")
            if saved is None or saved.get("version") != 1 or saved.get("family") != family:
                raise ValueError("init_lora requires an AnyFlow 2 adapter for the configured family.")
            config = dict(config)
            for key in ("num_horizon_basis", "shift", "final_step_size_scale"):
                if key in config and config[key] != saved[key]:
                    raise ValueError(f"AnyFlow 2 {key} conflicts with init_lora metadata.")
                config[key] = saved[key]
            configured = getattr(model.config, "distillation_config", None) or {}
            model.config.distillation_config = {**(configured if "anyflow2" in configured else {}), "anyflow2": config}
        component = model.get_trained_component()
        settings = basis_settings(config, family)
        if family == "anima" or uses_wan_t2v_readout(model.config):
            component.enable_anyflow2_head(*settings)
        else:
            if not model.PREDICTION_TYPE.is_flow_prediction or not getattr(component, "ANYFLOW2_OUTPUT_PROJECTIONS", None):
                raise ValueError("AnyFlow 2 requires a flow-matching component with a registered output projection.")
            install_native_projections(component, *settings)

    def __init__(self, teacher_model, student_model=None, *, noise_scheduler, config):
        super().__init__(teacher_model, student_model, config)
        self.family = self.config["model_family"]
        self.bases, self.shift = basis_settings(config, self.family)
        self.scale = getattr(noise_scheduler.config, "num_train_timesteps", 1000)
        self.final_step = float(config.get("final_step_size_scale", 0.3))
        self.steps = tuple(config.get("rollout_step_choices", [4]))
        if not self.steps or not all(_positive_integer(n) for n in self.steps):
            raise ValueError("rollout_step_choices must contain positive integers.")
        component = teacher_model.get_trained_component()
        backbone = component.core if self.family == "anima" else component
        self.native = any(isinstance(module, NativeIntervalProjection) for module in component.modules())
        self.shape = None
        if self.native and config.get("data_free_latent_shape"):
            raise ValueError(
                "Native AnyFlow 2 batches take their latent shape from the dataset. Remove data_free_latent_shape."
            )
        if not self.native:
            self.shape = tuple(
                config.get("data_free_latent_shape", [16, 128, 128] if self.family == "anima" else [16, 21, 60, 104])
            )
            patch = tuple(backbone.config.patch_size)
            if (
                len(self.shape) != (3 if self.family == "anima" else 4)
                or not all(_positive_integer(n) for n in self.shape)
                or self.shape[0] != backbone.config.in_channels
                or any(n % p for n, p in zip(self.shape[1:], patch[-(len(self.shape) - 1) :]))
            ):
                raise ValueError("data_free_latent_shape must match the model channels and patch geometry.")
        self.guidance = float(config.get("guidance_scale", 1.0 if self.native else (5.0 if self.family == "wan" else 3.0)))
        self.skip = tuple(
            config.get("teacher_guidance_skip_layers", [12] if self.family == "wan" and not self.native else []) or ()
        )
        if self.skip and self.family != "wan":
            raise ValueError("teacher_guidance_skip_layers is implemented for Wan.")
        self.mirror = bool(config.get("regression_mirror_raw", True))
        self.trajectory_weight = float(config.get("trajectory_loss_weight", 1.0))
        self.distribution_weight = float(config.get("distribution_loss_weight", 1.0))
        self.warmup = int(config.get("dm_warmup_iters", 200))
        heads = (
            [m for m in component.modules() if isinstance(m, NativeIntervalProjection)]
            if self.native
            else [backbone.proj_out]
        )
        # A family can already have a frozen training-assistant adapter on the backbone.
        student_names = list(getattr(heads[0].basis_proj, "lora_A", {}))
        if len(student_names) != 1:
            raise ValueError("AnyFlow 2 requires one student adapter on its output head before optimizer setup.")
        self.student_adapter = student_names[0]
        if any(self.student_adapter not in getattr(head.basis_proj, "lora_A", {}) for head in heads):
            raise ValueError("AnyFlow 2 PEFT targets must include each output head's basis_proj.")
        self.optimizer = None
        self.carries = {}
        self.pending_fake = []
        self.seed = int(config.get("seed") or 0)
        self.generators = {}
        raw_schedule(1, self.final_step)

    def initialize_training(self):
        component = self.teacher_model.get_trained_component()
        component.add_adapter(copy.deepcopy(component.peft_config[self.student_adapter]), adapter_name=self.fake_adapter)
        if getattr(getattr(self.teacher_model, "config", None), "adapter_model_precision", None) == "fp32":
            from diffusers.training_utils import cast_training_params

            cast_training_params(component, dtype=torch.float32)
        component.set_adapter(self.student_adapter)

    def prepare_optimizers_after_wrap(self):
        component = self.teacher_model.get_trained_component()
        self.fake_params = {name: param for name, param in component.named_parameters() if f".{self.fake_adapter}." in name}
        if getattr(self.teacher_model.accelerator, "distributed_type", None) == DistributedType.FSDP and getattr(
            self.teacher_model.config, "checkpoint_epoch_interval", None
        ):
            # Keep accumulated gradients on the sharded parameters across epoch checkpoints.
            self.teacher_model.accelerator.gradient_state.plugin_kwargs["sync_each_batch"] = True
        self.optimizer = torch.optim.AdamW(
            self.fake_params.values(), lr=float(self.config.get("discriminator_lr", 5e-5)), betas=(0.9, 0.95), weight_decay=0
        )

    def consumes_caption_batches(self):
        return not self.native

    @staticmethod
    def _native_condition(batch):
        AnyFlowDistiller._validate_video_batch(batch)
        shape = tuple(batch["latents"].shape)
        # Rebuild the noisy sample at each query. Keep all family-owned conditioning,
        # including masks, reference latents, lyrics, keyframes, and packed layout metadata.
        consumed = {
            "latent_batch",
            "noise",
            "input_noise",
            "noisy_latents",
            "flow_target",
            "target",
            "sigmas",
            "timesteps",
            "dataset_continuation",
            "latent_metadata",
            "filepaths",
        }
        inputs = {key: value for key, value in batch.items() if key not in consumed}
        if isinstance(inputs.get("grounding_batch"), GroundingBatch):
            inputs["grounding_batch"] = vars(inputs["grounding_batch"])

        # Samplers can return NumPy scalars in prompt and conditioning metadata.
        # Keep rollout checkpoints readable with the tensor-only loader.
        def checkpoint_value(value):
            if isinstance(value, np.generic):
                return value.item()
            if isinstance(value, np.ndarray):
                return value.tolist()
            return value

        inputs = tree_map(checkpoint_value, inputs)
        return {"model_inputs": inputs, "shape": shape}

    def prepare_batch(self, batch, model, state):
        condition = self._native_condition(batch)
        backend = batch["data_backend_id"]
        negative = {}
        if not self.native and self.guidance > 1:
            cache = StateTracker.get_dataset(backend).text_embed_cache
            negative = self._conditioning(cache, [self.config.get("negative_prompt", "")], negative=True)
        rollout = self._rollout("student", condition, backend)
        return dict(
            batch,
            generator_state=rollout,
            fake_condition=condition,
            negative=negative,
            global_step=state["global_step"],
            timesteps=model.flow_matching_timesteps_from_sigmas(shift_time(rollout.raw_start, self.shift)),
        )

    def _conditioning(self, cache, prompts, negative=False):
        # Single-record Wan cache entries may omit the batch axis.
        records = [
            cache.compute_embeddings_for_prompts([prompt], is_negative_prompt=negative, split_between_processes=False)
            for prompt in prompts
        ]
        if self.family == "anima":
            values = self.teacher_model.collate_prompt_embeds(records)
        else:
            values = {
                "prompt_embeds": torch.cat(
                    [record["prompt_embeds"].reshape(-1, *record["prompt_embeds"].shape[-2:]) for record in records]
                )
            }
        values["encoder_hidden_states"] = values.pop("prompt_embeds")
        return {key: value.to(self.teacher_model.accelerator.device) for key, value in values.items()}

    def prepare_caption_batch(self, caption_batch, model, state):
        captions = caption_batch["captions"]
        if not captions or len(captions) % 2:
            raise ValueError("AnyFlow 2 requires paired generator and fake-score caption batches.")
        size = len(captions) // 2
        cache = StateTracker.get_dataset(caption_batch["data_backend_id"]).text_embed_cache
        if self.native:
            raise ValueError(
                "This AnyFlow 2 family requires an image, video, or audio dataset with its native conditioning."
            )
        negative = (
            self._conditioning(cache, [self.config.get("negative_prompt", "")], negative=True) if self.guidance > 1 else {}
        )
        cond = self._conditioning(cache, captions[:size])
        fake = self._conditioning(cache, captions[size:])
        state_g = self._rollout("student", cond, caption_batch["data_backend_id"])
        return {
            "latents": state_g.latents,
            "timesteps": self.teacher_model.flow_matching_timesteps_from_sigmas(shift_time(state_g.raw_start, self.shift)),
            "generator_state": state_g,
            "fake_condition": fake,
            "negative": negative,
            "global_step": int(state["global_step"]),
            "data_backend_id": caption_batch["data_backend_id"],
        }

    def get_scheduler(self, scheduler=None):
        if self.native:
            return NativeAnyFlow2EulerScheduler(
                self.scale, self.shift, self.final_step, data_time=self.family in {"minimaxh3", "omnigen"}
            )
        return AnyFlow2EulerScheduler(self.scale, self.shift, self.final_step)

    def supports_special_scheduler_validation(self):
        return True

    @contextmanager
    def _role(self, role, *, train=False, sigma=None):
        component = self.teacher_model.get_trained_component()
        if self.family == "hdit_plus" and component.config.expert_routing == "fixed" and sigma is not None:
            # Native trajectories share a sigma. Switch only the expert that will run.
            expert = component.experts[int(component.router.fixed_ids(sigma)[0])]
            with expert.anyflow2_role(role, self.fake_adapter, train=train):
                yield
            return
        training = component.training
        previous = component.active_adapters()
        try:
            if role == "teacher":
                component.disable_lora()
            elif role == "fake":
                component.set_adapter(self.fake_adapter)
            component.train(train)
            yield
        finally:
            if role == "teacher":
                component.enable_lora()
            component.set_adapter(previous)
            component.train(training)

    def _rng(self, role):
        if role not in self.generators:
            acc = self.teacher_model.accelerator
            self.generators[role] = torch.Generator(device=acc.device).manual_seed(
                self.seed + 2 * acc.process_index + int(role == "fake")
            )
        return self.generators[role]

    def _rollout(self, role, condition, backend_id=None):
        if "model_inputs" in condition:
            shape = condition["shape"]
            device = self.teacher_model.accelerator.device
        else:
            embeds = condition["encoder_hidden_states"]
            shape = (embeds.shape[0], *self.shape)
            device = embeds.device
        rng = self._rng(role)
        idx = torch.randint(len(self.steps), (), device=device, generator=rng)
        if torch.distributed.is_initialized():
            torch.distributed.broadcast(idx, src=0)
        n = self.steps[int(idx)]
        batch_size = shape[0]
        # A pixel-space rollout carries the complete RGB state and conditioning.
        # Finish it at its original geometry before accepting a new aspect ratio.
        per_shape = "model_inputs" in condition and self.family != "hdit_plus"
        key = (role, n, backend_id, shape if per_shape else batch_size)
        carry = self.carries.get(key)
        # Earlier checkpoints stored one carry per role and step count.
        legacy = self.carries.get((role, n))
        if carry is None and legacy is not None and tuple(legacy[0].shape) == shape:
            carry = self.carries.pop((role, n))
        if carry is None:
            x = torch.randn(shape, device=device, generator=rng, dtype=torch.float32)
            i = 0
        else:
            x, condition, i = carry
        times = raw_schedule(n, self.final_step, x.device)
        return RolloutState(x, condition, times[i].expand(x.shape[0]), times[i + 1].expand(x.shape[0]), key, i)

    def _predict(self, x, sigma, cond, intervals=None, skip=None):
        model = self.teacher_model
        inputs = cond.get("model_inputs", cond)
        batch = dict(
            inputs,
            latents=inputs.get("latents", x),
            noisy_latents=x.to(inputs["latents"].dtype) if self.native else x,
            timesteps=model.flow_matching_timesteps_from_sigmas(sigma),
            sigmas=expand_time(sigma, x),
        )
        if isinstance(batch.get("grounding_batch"), dict):
            batch["grounding_batch"] = GroundingBatch(**batch["grounding_batch"])
        if skip:
            batch["skip_layers"] = skip
        if self.native:
            if "h3_pdd_step_index" in inputs:
                from simpletuner.helpers.models.minimaxh3.image import pdd_head_for_sigma

                batch["h3_pdd_step_index"] = pdd_head_for_sigma(float(sigma[0]))

            def predict():
                velocity = model.prediction_to_noiseward_flow(model.model_predict(dict(batch))["model_prediction"])
                if self.family == "flux2" and x.shape[1] == 32 and velocity.shape[1] == 128:
                    velocity = model._unpatchify_latents(velocity)
                if x.ndim == 5 and x.shape[2] == 1 and velocity.ndim == 4:
                    velocity = velocity.unsqueeze(2)
                if self.family == "hdit_plus" and intervals is not None:
                    if velocity.shape != (len(x), intervals.shape[2], *x.shape[1:]):
                        raise ValueError("HDiT+ returned an invalid interval batch.")
                    return velocity
                if velocity.shape != x.shape:
                    raise ValueError(f"AnyFlow 2 expected velocity shape {tuple(x.shape)}, got {tuple(velocity.shape)}.")
                return velocity

            if intervals is None:
                return predict().float()
            if self.family == "hdit_plus":
                with native_interval(intervals[0, 0]):
                    return predict().float()
            predictions = []
            for interval in intervals[0, 0].unbind(0):
                with native_interval(interval):
                    predictions.append(predict())
            return torch.stack(predictions, dim=1).float()
        if intervals is not None:
            batch["anyflow2_intervals"] = intervals
        return self.teacher_model.model_predict(batch)["model_prediction"].float()

    @torch.no_grad()
    def _teacher(self, x, sigma, cond, negative, skip=None):
        with self._role("teacher", sigma=sigma):
            v = self._predict(x, sigma, cond)
            if self.guidance > 1:
                if self.native:
                    uncond = dict(cond, model_inputs=AnyFlowDistiller._unconditional_batch(cond["model_inputs"]))
                else:
                    uncond = {k: v.expand(x.shape[0], *v.shape[1:]) for k, v in negative.items()}
                other = self._predict(x, sigma, uncond, skip=skip)
                v = other + self.guidance * (v - other)
        return v

    def _sample_between(self, t, r, role):
        # Packed family heads can flatten several samples and modalities into one row sequence.
        shape = (1,) if self.native else t.shape
        u = torch.rand(shape, device=t.device, generator=self._rng(role))
        return (r + u * (t - r)).clamp(torch.nextafter(r, t), torch.nextafter(t, r))

    def _curve(self, state, mirror):
        x, cond, raw_t, raw_r, key, i = state
        role, n = key[:2]
        raw_q = self._sample_between(raw_t, raw_r, role)
        t, r = shift_time(raw_t, self.shift), shift_time(raw_r, self.shift)
        q = shift_time(raw_q, self.shift).clamp(r, t)
        pairs = [(t, r), (t, q), (q, q)]
        if mirror:
            m = shift_time(
                (raw_t + raw_r - raw_q).clamp(torch.nextafter(raw_r, raw_t), torch.nextafter(raw_t, raw_r)), self.shift
            ).clamp(r, t)
            pairs.extend([(t, m), (m, m)])
        v = self._predict(x, t, cond, query_intervals(*pairs))
        xq = x - expand_time(t - q, x) * v[:, 1]
        points = [(xq.detach(), q, v[:, 2])]
        if mirror:
            points.append((x - expand_time(t - m, x) * v[:, 3].detach(), m, v[:, 4]))
        clean = xq - expand_time(q, x) * v[:, 1]
        if i + 1 == n:
            self.carries.pop(key, None)
        else:
            self.carries[key] = (x - expand_time(t - r, x) * v[:, 0].detach(), cond, i + 1)
        return clean, points, query_intervals((t, q)), v[:, 0]

    def _score_inputs(self, state, clean):
        raw_t, raw_r = state.raw_start, state.raw_end
        role = state.key[0]
        start, end = shift_time(raw_t, self.shift), shift_time(raw_r, self.shift)
        tau = shift_time(self._sample_between(raw_t, raw_r, role), self.shift).clamp(
            torch.nextafter(end, start), torch.nextafter(start, end)
        )
        noise = torch.randn(clean.shape, dtype=clean.dtype, device=clean.device, generator=self._rng(role))
        sigma = expand_time(tau, clean)
        return (1 - sigma) * clean.detach() + sigma.square().clamp_min(1e-8).sqrt() * noise, tau, noise

    def _distribution_loss(self, state, clean, query, negative):
        x, tau, noise = self._score_inputs(state, clean)
        sigma = expand_time(tau, x)
        with torch.no_grad():
            with self._role("fake", sigma=tau):
                fake = self._predict(x, tau, state.conditioning, query)[:, 0]
            real = self._teacher(x, tau, state.conditioning, negative)
            real_score = -(x + (1 - sigma) * real) / sigma.clamp_min(1e-6)
            fake_score = -(x + (1 - sigma) * fake) / sigma.clamp_min(1e-6)
            conditional = -noise / sigma.square().clamp_min(1e-8).sqrt()
            norm = (conditional - real_score).abs().flatten(1).mean(1).clamp_min(1e-6)
            grad = torch.nan_to_num((fake_score - real_score) / expand_time(norm, x))
        # Match the detached-target MSE gradient without cancellation in float32.
        delta = clean - clean.detach() + grad
        return 0.5 * self.distribution_weight * delta.square().mean()

    def compute_training_objective(self, batch):
        state = batch["generator_state"]
        negative = batch["negative"]
        clean, points, query, transition = self._curve(state, self.mirror)
        loss = (
            self.trajectory_weight
            * torch.stack(
                [F.mse_loss(v, self._teacher(x, q, state.conditioning, negative, self.skip)) for x, q, v in points]
            ).mean()
        )
        logs = {"anyflow2_trajectory_loss": loss.detach().item()}
        if self.family == "hdit_plus" and state.conditioning["model_inputs"].get("pixel_size") is not None:
            from simpletuner.helpers.models.hdit_plus.pixel_grid import endpoint_grid_loss

            # Only the rollout transition goes to r. The distribution estimate uses a random interior query.
            penalty, totals = endpoint_grid_loss(
                state.latents,
                transition,
                shift_time(state.raw_start, self.shift),
                shift_time(state.raw_end, self.shift),
                state.conditioning["model_inputs"]["pixel_size"],
            )
            loss = loss + self.teacher_model.ANYFLOW_ENDPOINT_GRID_WEIGHT * penalty
            logs["progress_loss_totals"] = totals
        if self.distribution_weight and batch["global_step"] >= self.warmup:
            dm = self._distribution_loss(state, clean, query, negative)
            loss = loss + dm
            logs["anyflow2_distribution_loss"] = dm.detach().item()
        self.pending_fake.append((batch.get("data_backend_id"), batch["fake_condition"]))
        return loss, logs

    def discriminator_step(self, prepared_batch, **kwargs):
        if getattr(self.teacher_model.accelerator, "optimizer_step_was_skipped", False):
            self.pending_fake.clear()
            return {}
        self.optimizer.zero_grad(set_to_none=True)
        wrapped = self.teacher_model.get_trained_component(unwrap_model=False)
        if is_compiled_module(wrapped):
            wrapped = wrapped._orig_mod
        count = len(self.pending_fake)
        total_loss = 0.0
        for backend_id, cond in self.pending_fake:
            state = self._rollout("fake", cond, backend_id)
            with torch.no_grad(), self._role("student", sigma=shift_time(state.raw_start, self.shift)):
                clean, _, query, _ = self._curve(state, False)
                x, tau, noise = self._score_inputs(state, clean)
            # DDP registers the student parameters at wrapping time. Reduce the
            # disjoint fake adapter gradients once after its accumulated backwards.
            sync = wrapped.no_sync() if isinstance(wrapped, DistributedDataParallel) else nullcontext()
            with sync, self._role("fake", train=True, sigma=tau):
                velocity = self._predict(x, tau, state.conditioning, query)[:, 0]
                loss = F.mse_loss(velocity, noise - clean) / count
                loss.backward()
                total_loss += loss.detach().item()
        params = list(self.fake_params.values())
        if isinstance(wrapped, DistributedDataParallel):
            group = wrapped.process_group
            used = torch.tensor([p.grad is not None for p in params], device=params[0].device, dtype=torch.int32)
            torch.distributed.all_reduce(used, group=group)
            for param, active in zip(params, used.tolist()):
                if active:
                    if param.grad is None:
                        param.grad = torch.zeros_like(param)
                    torch.distributed.all_reduce(param.grad, group=group)
                    param.grad.div_(torch.distributed.get_world_size(group))
        torch.nn.utils.clip_grad_norm_(params, self.config.get("discriminator_grad_clip", 10.0), error_if_nonfinite=True)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.pending_fake.clear()
        return {"anyflow2_fake_loss": total_loss}

    def _identity(self):
        acc = self.teacher_model.accelerator
        parameter = next(iter(self.fake_params.values()))
        mesh_layout = None
        if isinstance(parameter, DTensor):
            mesh = parameter.device_mesh.mesh
            mesh_layout = (tuple(mesh.shape), tuple(mesh.flatten().tolist()), tuple(map(str, parameter.placements)))
        return {
            "family": self.family,
            **({"flavour": getattr(self.teacher_model.config, "model_flavour", None)} if self.native else {}),
            "latent_shape": self.shape,
            "rollout_steps": self.steps,
            "shift": self.shift,
            "num_train_timesteps": self.scale,
            "num_horizon_basis": self.bases,
            "final_step_size_scale": self.final_step,
            "seed": self.seed,
            "world_size": acc.num_processes,
            "rank": acc.process_index,
            "gradient_accumulation_steps": acc.gradient_accumulation_steps,
            "device_type": acc.device.type,
            "distributed_type": str(getattr(acc, "distributed_type", "NO")),
            "mesh_layout": mesh_layout,
            "guidance_scale": self.guidance,
            "teacher_guidance_skip_layers": tuple(self.skip),
            "regression_mirror_raw": self.mirror,
            "dm_warmup_iters": self.warmup,
            "trajectory_loss_weight": self.trajectory_weight,
            "distribution_loss_weight": self.distribution_weight,
            "negative_prompt": self.config.get("negative_prompt", ""),
        }

    def on_save_checkpoint(self, step, ckpt_dir):
        acc = self.teacher_model.accelerator
        path = Path(ckpt_dir)
        gradients = {}
        if self.pending_fake:
            for name, param in self.teacher_model.get_trained_component().named_parameters():
                if param.requires_grad and param.grad is not None:
                    grad = param.grad
                    gradients[name] = grad.to_local() if isinstance(grad, DTensor) else grad
        torch.save(
            dict(
                identity=self._identity(),
                carries=self.carries,
                rng={k: g.get_state() for k, g in self.generators.items()},
                pending_fake=self.pending_fake,
                student_gradients=gradients,
            ),
            path / f"anyflow2_rollout_{acc.process_index}.pt",
        )

        def cpu_tensor(tensor):
            if isinstance(tensor, DTensor):
                tensor = tensor.full_tensor()
            return tensor.detach().cpu()

        if acc.is_main_process or any(isinstance(p, DTensor) for p in self.fake_params.values()):
            weights = {k: cpu_tensor(p) for k, p in self.fake_params.items()}
            optimizer = self.optimizer.state_dict()
            optimizer["state"] = {
                k: {name: cpu_tensor(value) for name, value in state.items()} for k, state in optimizer["state"].items()
            }
        if acc.is_main_process:
            torch.save(dict(weights=weights, optimizer=optimizer), path / "anyflow2_fake.pt")

    def on_load_checkpoint(self, ckpt_dir):
        if self.optimizer is None:
            return
        acc = self.teacher_model.accelerator
        path = Path(ckpt_dir)
        rollout = torch.load(path / f"anyflow2_rollout_{acc.process_index}.pt", weights_only=True, map_location=acc.device)
        expected = self._identity()
        changed = [key for key, value in expected.items() if rollout["identity"].get(key) != value]
        if changed:
            raise ValueError(f"AnyFlow 2 rollout configuration differs from checkpoint for {', '.join(changed)}.")
        self.pending_fake = rollout.get("pending_fake", [])
        student_gradients = rollout.get("student_gradients", {})
        for name, param in self.teacher_model.get_trained_component().named_parameters():
            if param.requires_grad:
                grad = student_gradients.get(name)
                if grad is not None and isinstance(param, DTensor):
                    grad = DTensor.from_local(
                        grad, param.device_mesh, param.placements, shape=param.shape, stride=param.stride()
                    )
                param.grad = grad
        self.carries = rollout["carries"]
        self.generators.clear()
        for role, rng in rollout["rng"].items():
            self._rng(role).set_state(rng.cpu())
        data = torch.load(path / "anyflow2_fake.pt", weights_only=True, map_location="cpu")
        with torch.no_grad():
            for param_id, (k, p) in zip(
                data["optimizer"]["param_groups"][0]["params"], self.fake_params.items(), strict=True
            ):
                weight = data["weights"][k]
                if isinstance(p, DTensor):

                    def to_shards(value):
                        return distribute_tensor(value.to(p.device), p.device_mesh, p.placements)

                    weight = to_shards(weight)
                    for key, value in data["optimizer"]["state"].get(param_id, {}).items():
                        if value.shape == p.shape:
                            data["optimizer"]["state"][param_id][key] = to_shards(value)
                p.copy_(weight)
        self.optimizer.load_state_dict(data["optimizer"])


DistillationRegistry.register(
    "anyflow2",
    AnyFlow2Distiller,
    requires_distillation_cache=False,
    data_requirements=[[DatasetType.CAPTION, DatasetType.IMAGE, DatasetType.VIDEO, DatasetType.AUDIO]],
    is_data_generator=True,
)
