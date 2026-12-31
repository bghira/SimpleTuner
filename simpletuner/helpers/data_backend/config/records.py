"""Configuration for local text, conversation and decision records."""

from simpletuner.helpers.data_backend.dataset_types import DatasetType, resolve_dataset_train_batch_size
from simpletuner.helpers.data_backend.records import validate_record_source

from .base import BaseBackendConfig
from .validators import validate_backend_id


class RecordBackendConfig(BaseBackendConfig):
    @classmethod
    def from_dict(cls, backend_dict, args):
        config = cls(
            id=backend_dict["id"],
            backend_type=backend_dict.get("type", "local"),
            dataset_type=DatasetType(backend_dict["dataset_type"]),
            disabled=backend_dict.get("disabled", backend_dict.get("disable", False)),
            config=backend_dict.copy(),
        )
        config.apply_defaults(args)
        return config

    def apply_defaults(self, args):
        self.config["train_batch_size"] = resolve_dataset_train_batch_size(self.config, args)
        self.config.setdefault("shuffle", True)
        self.config.setdefault("repeats", 0)

    def validate(self, args):
        validate_backend_id(self.id)
        validate_record_source(self.config)
