"""Live controls for trainer-managed Optimi AdamW runs."""

import math

from .models import Change


def _supported(trainer):
    config = trainer.config
    if getattr(config, "optimizer", None) != "optimi-adamw" or getattr(trainer, "optimizer", None) is None:
        return False
    if trainer.sidecar_optimizer is not None or any(
        getattr(config, key, False)
        for key in (
            "use_deepspeed_optimizer",
            "use_deepspeed_scheduler",
            "fsdp_enable",
            "use_fsdp",
            "is_schedulefree",
            "optimizer_cpu_offload_method",
            "optimizer_release_gradients",
            "optimizer_offload_gradients",
            "fuse_optimizer",
        )
    ):
        return False
    from optimi import AdamW

    optimizer = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    return isinstance(optimizer, AdamW) and getattr(trainer.accelerator.state, "deepspeed_plugin", None) is None


def _positive(value):
    if type(value) not in (int, float) or not 0 < value < math.inf:
        raise ValueError("Expected a finite positive number")
    try:
        return float(value)
    except OverflowError as error:
        raise ValueError("Value is too large") from error


class GradientLimit:
    name = "max_grad_norm"
    alias = None

    def available(self, trainer):
        return _supported(trainer) and trainer.config.grad_clip_method in ("norm", "value")

    def read(self, trainer):
        return trainer.config.max_grad_norm

    def describe(self, trainer):
        return {
            "value": self.read(trainer),
            "type": "number",
            "constraint": f"> 0 ({trainer.config.grad_clip_method} clipping)",
        }

    def prepare(self, trainer, value):
        return Change(self.name, self.read(trainer), _positive(value), None)

    def apply(self, trainer, change):
        trainer.config.max_grad_norm = change.value

    def rollback(self, trainer, change):
        trainer.config.max_grad_norm = change.previous


class LearningRate:
    name = "learning_rate"
    alias = None

    def available(self, trainer):
        if not _supported(trainer) or trainer.config.lr_scheduler != "constant" or trainer.config.is_lr_scheduler_disabled:
            return False
        from torch.optim.lr_scheduler import LambdaLR

        scheduler = getattr(trainer.lr_scheduler, "scheduler", trainer.lr_scheduler)
        if not isinstance(scheduler, LambdaLR):
            return False
        groups = trainer.optimizer.param_groups
        if not groups or any("initial_lr" not in group for group in groups):
            return False
        rates = [group["lr"] for group in groups]
        return rates[0] > 0 and rates == scheduler.base_lrs == scheduler.get_last_lr()

    def read(self, trainer):
        return trainer.optimizer.param_groups[0]["lr"]

    def describe(self, trainer):
        return {"value": self.read(trainer), "type": "number", "constraint": "> 0 (first group, constant schedule)"}

    def prepare(self, trainer, value):
        value = _positive(value)
        groups = trainer.optimizer.param_groups
        previous = self.read(trainer)
        rates = [value] + [value * (group["lr"] / previous) for group in groups[1:]]
        if any(not math.isfinite(lr) or (lr == 0 and group["lr"] != 0) for lr, group in zip(rates, groups)):
            raise ValueError("Cannot preserve parameter group learning rates")
        return Change(
            self.name,
            previous,
            value,
            dict(
                rates=rates,
                groups=[(group["lr"], group["initial_lr"]) for group in groups],
                scheduler=trainer.lr_scheduler.state_dict(),
                configured=trainer.config.learning_rate,
                logged=trainer.lr,
            ),
        )

    def apply(self, trainer, change):
        rates = change.state["rates"]
        for group, rate in zip(trainer.optimizer.param_groups, rates, strict=True):
            group["lr"] = group["initial_lr"] = rate
        state = dict(change.state["scheduler"], base_lrs=rates.copy(), _last_lr=rates.copy())
        trainer.lr_scheduler.load_state_dict(state)
        if trainer.lr_scheduler.get_last_lr() != rates:
            raise RuntimeError("Scheduler did not accept new learning rates")
        trainer.lr = trainer.config.learning_rate = change.value

    def rollback(self, trainer, change):
        for group, old in zip(trainer.optimizer.param_groups, change.state["groups"], strict=True):
            group["lr"], group["initial_lr"] = old
        trainer.lr_scheduler.load_state_dict(change.state["scheduler"])
        trainer.config.learning_rate = change.state["configured"]
        trainer.lr = change.state["logged"]
