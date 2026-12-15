"""Explicit runtime capabilities. Startup configuration alone never grants write access."""

from dataclasses import dataclass
from functools import cache

from .models import Change
from .optimization import GradientLimit, LearningRate


@dataclass(frozen=True)
class Interval:
    name: str
    alias: str | None
    minimum: int
    value_type: str

    @classmethod
    def from_field(cls, name):
        from simpletuner.simpletuner_sdk.server.services.field_registry import ValidationRuleType, field_registry
        from simpletuner.simpletuner_sdk.server.services.field_registry.types import ParserType

        field = field_registry.get_field(name)
        if field.parser_type != ParserType.INTEGER:
            raise ValueError(f"{name} must be an integer interval")
        (minimum,) = (rule.value for rule in field.validation_rules if rule.rule_type == ValidationRuleType.MIN)
        (alias,) = field.aliases or [None]
        return cls(name, alias.removeprefix("--") if alias else None, minimum, field.parser_type.value)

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
        return {
            "value": self.read(trainer),
            "type": self.value_type,
            "constraint": f">= {self.minimum}",
            "alias": self.alias,
        }

    def prepare(self, trainer, value):
        if type(value) is not int or value < self.minimum:
            raise ValueError(f"{self.name} requires an integer >= {self.minimum}")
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


@cache
def handlers():
    """Load startup metadata only in the trainer and server, never in the worker relay."""
    return {
        handler.name: handler
        for handler in (
            Interval.from_field("checkpoint_step_interval"),
            Interval.from_field("checkpoint_epoch_interval"),
            Interval.from_field("validation_step_interval"),
            Interval.from_field("validation_epoch_interval"),
            GradientLimit(),
            LearningRate(),
        )
    }


def normalize(changes):
    if not changes:
        raise ValueError("At least one change is required")
    registered = handlers()
    aliases = {h.alias: h.name for h in registered.values() if h.alias}
    normalized = {}
    for key, value in changes.items():
        key = key.removeprefix("--")
        name = aliases.get(key, key)
        if name not in registered:
            raise ValueError(f"Unsupported runtime setting: {name}")
        if name in normalized:
            raise ValueError(f"Duplicate runtime setting: {name}")
        normalized[name] = value
    return normalized
