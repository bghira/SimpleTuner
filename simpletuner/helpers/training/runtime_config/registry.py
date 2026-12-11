"""Explicit runtime capabilities. Startup configuration alone never grants write access."""

from dataclasses import dataclass

from .models import Change
from .optimization import GradientLimit, LearningRate


@dataclass(frozen=True)
class Interval:
    name: str
    alias: str | None = None

    def available(self, trainer):
        if self.name.startswith("checkpoint_"):
            return True
        config = trainer.config
        return (
            trainer.validation is not None
            and not getattr(config, "validation_disable", False)
            and trainer.validation.config is config
            and bool(trainer.validation.validation_prompt_metadata)
            and (config.model_family != "ideogram" or config.ideogram_validation)
        )

    def read(self, trainer):
        current = getattr(trainer.config, self.name, None)
        if current in (None, "", "None", 0) and self.alias:
            current = getattr(trainer.config, self.alias, None)
        return int(current) if current not in (None, "", "None", 0) else None

    def describe(self, trainer):
        return {"value": self.read(trainer), "type": "integer", "constraint": ">= 1", "alias": self.alias}

    def prepare(self, trainer, value):
        if type(value) is not int or value < 1:
            raise ValueError(f"{self.name} requires a positive integer")
        keys = [self.name]
        if self.alias:
            keys.append(self.alias)
        return Change(
            self.name, self.read(trainer), value, {k: vars(trainer.config)[k] for k in keys if k in vars(trainer.config)}
        )

    def apply(self, trainer, change):
        setattr(trainer.config, self.name, change.value)
        if self.alias:
            setattr(trainer.config, self.alias, change.value)

    def rollback(self, trainer, change):
        for key in (self.name, self.alias):
            if key:
                vars(trainer.config).pop(key, None)
        vars(trainer.config).update(change.state)


HANDLERS = {
    handler.name: handler
    for handler in (
        Interval("checkpoint_step_interval", "checkpointing_steps"),
        Interval("checkpoint_epoch_interval"),
        Interval("validation_step_interval", "validation_steps"),
        Interval("validation_epoch_interval"),
        GradientLimit(),
        LearningRate(),
    )
}
ALIASES = {handler.alias: handler.name for handler in HANDLERS.values() if handler.alias}


def normalize(changes):
    if not changes:
        raise ValueError("At least one change is required")
    normalized = {}
    for key, value in changes.items():
        key = key.removeprefix("--")
        name = ALIASES.get(key, key)
        if name not in HANDLERS:
            raise ValueError(f"Unsupported runtime setting: {name}")
        if name in normalized:
            raise ValueError(f"Duplicate runtime setting: {name}")
        normalized[name] = value
    return normalized
