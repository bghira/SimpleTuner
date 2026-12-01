"""Dataloader iterator functions for multi-backend sampling."""

import hashlib
import json
import logging
import os
from typing import Any, Dict, Optional, Union

import torch

from simpletuner.helpers.data_backend.runtime.schedule import dataset_is_active
from simpletuner.helpers.training.exceptions import MultiDatasetExhausted
from simpletuner.helpers.training.multi_process import gather_across_processes, should_log
from simpletuner.helpers.training.state_tracker import StateTracker

logger = logging.getLogger("DataBackendFactory")
if should_log():
    logger.setLevel(os.environ.get("SIMPLETUNER_LOG_LEVEL", "INFO"))
else:
    logger.setLevel(logging.ERROR)

prefetch_log = logging.getLogger("DataBackendPrefetch")
if should_log():
    prefetch_log.setLevel(os.environ.get("SIMPLETUNER_PREFETCH_LOG_LEVEL", "INFO"))
else:
    prefetch_log.setLevel(logging.ERROR)

_SCALED_SAMPLERS: dict[int, "ScaledDatasetSampler"] = {}
_MAX_TORCH_SEED = 2**63 - 1


def prefetch_log_debug(message: str) -> None:
    from simpletuner.helpers.training.multi_process import rank_info

    prefetch_log.debug(f"{rank_info()} {message}")


def _set_epoch_step_for_training_step(step: int) -> None:
    args = StateTracker.get_args()
    grad_steps = getattr(args, "gradient_accumulation_steps", 1) if args is not None else 1
    if isinstance(grad_steps, (int, float)):
        gradient_accumulation_steps = max(1, int(grad_steps))
    else:
        gradient_accumulation_steps = 1
    StateTracker.set_epoch_step(int(step / gradient_accumulation_steps))


def _selection_generator(step: int, *, mixer=None) -> torch.Generator:
    base_seed = getattr(StateTracker.get_args(), "seed", 0) if mixer is None else mixer.seed
    generator = torch.Generator(device="cpu")
    generator.manual_seed((int(base_seed or 0) + int(step)) % _MAX_TORCH_SEED)
    return generator


def select_dataloader_index(step: int, backends: Dict[str, Any], *, mixer=None) -> Optional[str]:
    if not backends:
        raise ValueError("No data backends available for selection.")

    weights = []
    backend_ids = []
    inactive_ids = []
    for backend_id in sorted(backends):
        backend = backends[backend_id]
        weight = get_backend_weight(backend_id, backend, step, mixer=mixer)
        if weight <= 0:
            inactive_ids.append(backend_id)
            continue
        weights.append(weight)
        backend_ids.append(backend_id)

    if not backend_ids:
        # No active datasets available for sampling
        # Check if any datasets have been exhausted - if so, this is a normal epoch end
        # If no datasets have been exhausted, this is a misconfiguration error
        exhausted = StateTracker.exhausted_backends if mixer is None else mixer.dataset_ids.difference(backends)
        if exhausted:
            return None
        next_step = (StateTracker.get_global_step() or 0) + 1 if mixer is None else mixer.optimizer_step + 1
        current_epoch = StateTracker.get_epoch() if mixer is None else mixer.epoch
        raise ValueError(
            f"No active datasets available for sampling at epoch {current_epoch}, step {next_step}. "
            "Adjust start_epoch/start_step so at least one dataset is active."
        )

    weights_tensor = torch.tensor(weights, dtype=torch.float32)
    total = weights_tensor.sum()
    if total <= 0:
        raise ValueError("All backend sampling weights are zero.")
    weights_tensor /= total

    chosen_index = torch.multinomial(weights_tensor, 1, generator=_selection_generator(step, mixer=mixer)).item()
    chosen_backend_id = backend_ids[chosen_index]

    return chosen_backend_id


def get_backend_weight(backend_id: str, backend: Any, step: int, *, mixer=None) -> float:
    if isinstance(backend, dict):
        backend_config = backend
    else:
        backend_config = getattr(backend, "config", None)
        if not isinstance(backend_config, dict):
            backend_config = StateTracker.get_data_backend_config(backend_id)
    prob = backend_config.get("probability", 1)

    sampling_method = (
        getattr(StateTracker.get_args(), "data_backend_sampling", "uniform") if mixer is None else mixer.sampling_method
    )
    if not isinstance(sampling_method, str):
        sampling_method = "uniform"

    epoch = StateTracker.get_epoch() if mixer is None else mixer.epoch
    optimizer_step = step if mixer is None else mixer.optimizer_step
    is_active, _ = dataset_is_active(
        backend_id, backend_config, step_hint=optimizer_step, epoch_hint=epoch, update_state=mixer is None
    )
    if not is_active:
        return 0.0

    if sampling_method == "uniform":
        return prob
    elif sampling_method == "auto-weighting":
        if mixer is not None:
            length_factor = mixer.dataset_batches[backend_id]
        else:
            dataset_length = StateTracker.get_dataset_size(backend_id)
            try:
                total = sum(StateTracker.get_dataset_size(b) for b in StateTracker.get_datasets("image", "video", "audio"))
            except Exception:
                total = 0
            length_factor = dataset_length / (total or dataset_length or 1)

        adjusted_prob = prob * length_factor

        disable_step = backend_config.get("disable_after_epoch_step", None)
        try:
            disable_step = int(disable_step) if disable_step else None
        except (TypeError, ValueError):
            disable_step = None
        if disable_step is None:
            disable_step = float("inf")
        try:
            current_step = int(step)
        except Exception:
            current_step = 0
        adjusted_prob = 0 if current_step > disable_step else max(0, adjusted_prob * (1 - current_step / disable_step))

        return adjusted_prob
    else:
        raise ValueError(f"Unknown sampling weighting method: {sampling_method}")


def _read_slider_strength(backend_id: str, backend: Any, slider_key: str = "slider_strength") -> Optional[float]:
    """
    Attempt to read a numeric slider strength from the backend or its config.
    """
    strength = None
    candidate = None
    if isinstance(backend, dict):
        candidate = backend.get(slider_key, None)
    else:
        candidate = getattr(backend, slider_key, None)
        if candidate is None:
            backend_config = getattr(backend, "config", None)
            if isinstance(backend_config, dict):
                candidate = backend_config.get(slider_key, None)
            else:
                backend_config = StateTracker.get_data_backend_config(backend_id)
                if isinstance(backend_config, dict):
                    candidate = backend_config.get(slider_key, None)

    if candidate is None:
        return None
    try:
        strength = float(candidate)
    except (TypeError, ValueError):
        return None
    return strength


class ScaledDatasetSampler:
    """
    Alternates sampling across positive, negative, and unscaled (neutral) slider groups.
    Selection within a group still honours backend probabilities via get_backend_weight.
    """

    def __init__(self, slider_key: str = "slider_strength") -> None:
        self.slider_key = slider_key
        self._groups: dict[str, list[str]] = {"positive": [], "negative": [], "neutral": []}
        self._phase_index: int = 0
        self._has_scaled_groups: bool = False

    def rebuild(self, backends: Dict[str, Any]) -> None:
        self._groups = {"positive": [], "negative": [], "neutral": []}
        for backend_id in sorted(backends):
            backend = backends[backend_id]
            strength = _read_slider_strength(backend_id, backend, self.slider_key)
            if strength is None:
                self._groups["neutral"].append(backend_id)
            elif strength < 0:
                self._groups["negative"].append(backend_id)
            elif strength > 0:
                self._groups["positive"].append(backend_id)
            else:
                self._groups["neutral"].append(backend_id)
        self._has_scaled_groups = bool(self._groups["positive"] or self._groups["negative"])
        order = self._phase_order()
        if not order:
            self._phase_index = 0
        else:
            self._phase_index = self._phase_index % len(order)

    def has_scaled_groups(self) -> bool:
        return self._has_scaled_groups

    def remove_backend(self, backend_id: str) -> None:
        for group in self._groups.values():
            if backend_id in group:
                group.remove(backend_id)
        self._groups = {k: v for k, v in self._groups.items()}
        self._has_scaled_groups = bool(self._groups["positive"] or self._groups["negative"])
        if self._phase_index >= len(self._phase_order()):
            self._phase_index = 0

    def _phase_order(self) -> list[str]:
        # Fixed order with empty groups removed.
        return [phase for phase in ("positive", "negative", "neutral") if self._groups.get(phase)]

    def _choose_from_group(self, group: str, step: int, backends: Dict[str, Any], *, mixer=None) -> Optional[str]:
        backend_ids = [backend_id for backend_id in self._groups.get(group, []) if backend_id in backends]
        if not backend_ids:
            return None
        weights: list[float] = []
        filtered_ids: list[str] = []
        for backend_id in backend_ids:
            try:
                weight = get_backend_weight(backend_id, backends[backend_id], step, mixer=mixer)
            except Exception:
                weight = 0.0
            if weight <= 0:
                continue
            filtered_ids.append(backend_id)
            weights.append(weight)
        if not filtered_ids:
            return None
        weights_tensor = torch.tensor(weights, dtype=torch.float32)
        total = weights_tensor.sum()
        if total <= 0:
            return None
        weights_tensor /= total
        chosen_index = torch.multinomial(weights_tensor, 1, generator=_selection_generator(step, mixer=mixer)).item()
        return filtered_ids[chosen_index]

    def next_backend_id(self, step: int, backends: Dict[str, Any], *, mixer=None) -> Optional[str]:
        """
        Return the next backend id following the fixed positive -> negative -> neutral cycle.
        """
        phases = self._phase_order()
        if not phases:
            return None
        attempts = 0
        while attempts < len(phases):
            phase = phases[self._phase_index % len(phases)]
            candidate = self._choose_from_group(phase, step, backends, mixer=mixer)
            self._phase_index = (self._phase_index + 1) % len(phases)
            if candidate is not None:
                return candidate
            attempts += 1
        return None


def _get_scaled_sampler(backends: Dict[str, Any]) -> Optional[ScaledDatasetSampler]:
    """
    Lazily build and cache a ScaledDatasetSampler keyed by the backends object's id.
    """
    if not backends:
        return None
    key = id(backends)
    sampler = _SCALED_SAMPLERS.get(key)
    if sampler is None:
        sampler = ScaledDatasetSampler()
        _SCALED_SAMPLERS[key] = sampler
    sampler.rebuild(backends)
    if not any(sampler._groups.values()):
        return None
    return sampler


def agree_training_batch_counts(local_counts):
    """Report the number of batches each dataset can supply on every rank."""
    counts_by_rank = gather_across_processes(local_counts)
    if any(counts.keys() != local_counts.keys() for counts in counts_by_rank):
        raise ValueError("Training ranks must have the same dataset bindings.")
    agreed = {}
    for name in local_counts:
        counts = [rank[name] for rank in counts_by_rank]
        if all(count is None for count in counts):
            agreed[name] = None
        elif any(count is None for count in counts):
            raise ValueError(f"Training ranks disagree on whether dataset {name!r} has a complete schedule.")
        else:
            agreed[name] = min(counts)
    uneven = {name: limit for name, limit in agreed.items() if any(counts[name] != limit for counts in counts_by_rank)}
    return agreed, uneven


class RoundRobinSchedule:
    """The first enabled dataset sets epoch length. Each eligible dataset supplies one batch per turn."""

    def __init__(self, backends):
        self.order = []
        for name, backend in backends.items():
            probability = backend.config.get("probability", 1)
            if probability == 0:
                continue
            if (
                probability not in (None, 1)
                or _read_slider_strength(name, backend) not in (None, 0)
                or backend.config.get("disable_after_epoch_step")
            ):
                raise ValueError("Round-robin mixing requires equal weights without slider groups or weight decay.")
            self.order.append(name)
        if not self.order:
            raise ValueError("Round-robin mixing requires an enabled primary dataset.")
        self.primary = self.order[0]
        active, schedule = dataset_is_active(
            self.primary, backends[self.primary], epoch_hint=1, step_hint=0, update_state=False
        )
        if not active or schedule["end_epoch"] is not None or schedule["end_step"] is not None:
            raise ValueError("The first round-robin dataset must stay active throughout training.")
        if any(order != self.order for order in gather_across_processes(self.order)):
            raise ValueError("Round-robin mixing requires the same dataset order on every rank.")
        self.phase = 0

    def select(self, mixer):
        for offset in range(len(self.order)):
            index = (self.phase + offset) % len(self.order)
            name = self.order[index]
            backend = mixer.active_backends.get(name)
            if backend is None and name == self.primary:
                return None
            if (
                backend is not None
                and dataset_is_active(
                    name, backend, epoch_hint=mixer.epoch, step_hint=mixer.optimizer_step, update_state=False
                )[0]
            ):
                self.phase = (index + 1) % len(self.order)
                return name
        return None

    def fetch(self, name, backend, epoch):
        try:
            return next(iter(backend))
        except MultiDatasetExhausted:
            if name == self.primary:
                return False
        backend.sampler.restart_mixing_pass(epoch)
        try:
            return next(iter(backend))
        except MultiDatasetExhausted as exc:
            raise ValueError(f"Round-robin dataset {name!r} has no complete batch.") from exc


class DatasetMixer:
    """Keep the fetched selection phase separate from the trainer's acknowledged frontier."""

    def __init__(self, backends, epoch, step, saved=None, *, optimizer_step=0, accumulated_microbatches=0):
        self.sampler = ScaledDatasetSampler()
        keys = (
            "probability",
            "slider_strength",
            "start_epoch",
            "end_epoch",
            "start_step",
            "end_step",
            "disable_after_epoch_step",
        )
        settings = {name: {key: dataset.config.get(key) for key in keys} for name, dataset in backends.items()}
        args = StateTracker.get_args()
        self.seed = args.seed
        self.sampling_method = getattr(args, "data_backend_sampling", "uniform")
        self.gradient_accumulation_steps = max(1, int(getattr(args, "gradient_accumulation_steps", 1)))
        counts, limits = {}, {}
        if self.sampling_method in ("auto-weighting", "round-robin") or torch.distributed.is_initialized():
            counts, limits = agree_training_batch_counts(
                {name: dataset.training_batch_count() for name, dataset in backends.items()}
            )
        self.dataset_batches = counts if self.sampling_method == "auto-weighting" else {}
        if None in self.dataset_batches.values():
            raise ValueError("Automatic dataset weighting requires exact training batch counts.")
        self.round_robin = RoundRobinSchedule(backends) if self.sampling_method == "round-robin" else None
        if self.round_robin:
            if any(counts[name] == 0 for name in self.round_robin.order):
                raise ValueError("Each enabled round-robin dataset must provide a complete batch on every rank.")
            # Auxiliary datasets start another pass when they run out of batches.
            limits = {name: limit for name, limit in limits.items() if name == self.round_robin.primary}
        self.remaining_batches = limits.copy()
        identity = [settings, self.seed, self.sampling_method, self.gradient_accumulation_steps]
        if self.round_robin:
            identity.append(self.round_robin.order)
        if self.dataset_batches:
            identity.append(self.dataset_batches)
        if limits:
            identity.append({"rank_agreed_limits": limits})
        self.revision = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.epoch = epoch
        self.step = step
        self.optimizer_step = optimizer_step
        self.accumulated_microbatches = accumulated_microbatches
        self.dataset_ids = set(backends)
        self.active_backends = dict(backends)
        if saved is not None:
            if saved["version"] != 2 or saved["revision"] != self.revision or saved["epoch"] != epoch:
                raise ValueError("Dataset mixing resume requires the same datasets, epoch, weights and sampling settings.")
            self.step = saved["step"]
            self.optimizer_step = saved["optimizer_step"]
            self.accumulated_microbatches = saved["accumulated_microbatches"]
            for name in saved["exhausted_backends"]:
                del self.active_backends[name]
            if limits:
                self.remaining_batches = saved["remaining_batches"].copy()
            self.sampler.rebuild(self.active_backends)
            if self.round_robin:
                if not 0 <= saved["phase"] < len(self.round_robin.order):
                    raise ValueError("Invalid round-robin checkpoint phase.")
                self.round_robin.phase = saved["phase"]
            else:
                self.sampler._phase_index = saved["phase"]
        else:
            for name, limit in limits.items():
                if limit == 0:
                    del self.active_backends[name]

    def advance(self, dataset_id):
        self.step += 1
        completed, self.accumulated_microbatches = divmod(
            self.accumulated_microbatches + 1, self.gradient_accumulation_steps
        )
        self.optimizer_step += completed
        if dataset_id in self.remaining_batches:
            self.remaining_batches[dataset_id] -= 1
            if self.remaining_batches[dataset_id] == 0:
                del self.active_backends[dataset_id]
                self.sampler.remove_backend(dataset_id)

    def state_dict(self):
        state = {
            "version": 2,
            "revision": self.revision,
            "epoch": self.epoch,
            "step": self.step,
            "optimizer_step": self.optimizer_step,
            "accumulated_microbatches": self.accumulated_microbatches,
            "phase": self.round_robin.phase if self.round_robin else self.sampler._phase_index,
            "exhausted_backends": sorted(self.dataset_ids.difference(self.active_backends)),
        }
        if self.remaining_batches:
            state["remaining_batches"] = self.remaining_batches.copy()
        return state


def random_dataloader_iterator(
    step: int,
    backends: Dict[str, Any],
    *,
    update_epoch_step: bool = True,
    mixer: Optional[DatasetMixer] = None,
) -> Union[Any, bool]:
    if mixer is not None:
        backends = mixer.active_backends
        step = mixer.step + 1
    elif not backends:
        raise ValueError("No data backends provided to iterator.")
    prefetch_log_debug("Random dataloader iterator launched.")
    logger.debug(f"Backends to select from {backends}")
    while backends:
        if update_epoch_step:
            _set_epoch_step_for_training_step(step)

        sampler = mixer.sampler if mixer is not None else _get_scaled_sampler(backends)
        if mixer is not None and mixer.round_robin:
            chosen_backend_id = mixer.round_robin.select(mixer)
        else:
            if mixer is not None:
                sampler.rebuild(backends)
            chosen_backend_id = None
            if sampler and sampler.has_scaled_groups():
                chosen_backend_id = sampler.next_backend_id(step, backends, mixer=mixer)
            if chosen_backend_id is None:
                chosen_backend_id = select_dataloader_index(step, backends, mixer=mixer)
        if chosen_backend_id is None:
            # No active backends available - signal epoch end
            logger.info(
                "No active datasets available for sampling. "
                "This may happen when datasets with start_epoch/start_step are waiting to become active. "
                "Ending epoch early."
            )
            if mixer is None:
                StateTracker.clear_exhausted_buckets()
                _SCALED_SAMPLERS.pop(id(backends), None)
            return False
        backend = backends.get(chosen_backend_id)
        if backend is None:
            raise KeyError(f"Selected backend {chosen_backend_id} not found.")

        try:
            if mixer is not None and mixer.round_robin:
                batch = mixer.round_robin.fetch(chosen_backend_id, backend, mixer.epoch)
                if batch is False:
                    return False
            else:
                batch = backend.get_data_loader() if hasattr(backend, "get_data_loader") else next(iter(backend))
            if mixer is not None:
                mixer.advance(chosen_backend_id)
                batch["dataset_mixer_state"] = mixer.state_dict()
            return batch
        except MultiDatasetExhausted:
            config = getattr(backend, "config", None)
            if not isinstance(config, dict):
                config = StateTracker.get_data_backend_config(chosen_backend_id)
            schedule_owns_repeats = (
                getattr(backend, "uses_native_schedule", False) is True
                or getattr(backend, "tracks_consumed_batches", False) is True
            )
            repeats = 0 if schedule_owns_repeats else config.get("repeats", False)
            if repeats and repeats > 0 and StateTracker.get_repeats(chosen_backend_id) < repeats:
                StateTracker.increment_repeats(chosen_backend_id)
                logger.debug(
                    f"Dataset (name={chosen_backend_id}) is now sampling its {StateTracker.get_repeats(chosen_backend_id)} repeat out of {repeats} total allowed."
                )
                continue
            del backends[chosen_backend_id]
            if mixer is None:
                StateTracker.backend_exhausted(chosen_backend_id)
                StateTracker.set_repeats(data_backend_id=chosen_backend_id, repeats=0)
            logger.debug("Dataset %s exhausted its schedule.", chosen_backend_id)
            if sampler:
                sampler.remove_backend(chosen_backend_id)
    if mixer is None:
        StateTracker.clear_exhausted_buckets()
        _SCALED_SAMPLERS.pop(id(backends), None)
    return False
