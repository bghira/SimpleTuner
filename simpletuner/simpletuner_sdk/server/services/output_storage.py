"""Account-scoped destinations for training outputs."""

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from .cloud.auth.credential_encryption import decrypt_credential, encrypt_credential
from .cloud.storage.base import BaseSQLiteStore


class Destination(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=80, pattern=r"^[\w -]+$")
    kind: Literal["directory", "hub", "s3"]
    path: str = ""
    repo: str = ""
    bucket: str = ""
    endpoint: str = Field("", pattern=r"^(https://[a-zA-Z0-9.-]+(:[0-9]+)?/?)?$")
    region: str = ""
    checkpoints: bool = False
    validations: bool = False
    access_key: SecretStr | None = Field(None, exclude=True)
    secret_key: SecretStr | None = Field(None, exclude=True)

    @model_validator(mode="after")
    def validate_destination(self):
        if self.kind == "directory" and not self.path:
            raise ValueError("Enter an output directory.")
        if self.kind == "hub":
            from huggingface_hub.utils import validate_repo_id

            validate_repo_id(self.repo)
        if self.kind == "s3":
            if not self.bucket or "/" in self.bucket or ".." in self.path.split("/"):
                raise ValueError("Enter a bucket name.")
            if bool(self.access_key) != bool(self.secret_key):
                raise ValueError("Enter both S3 credentials.")
        elif self.access_key or self.secret_key:
            raise ValueError("Only S3 destinations take access keys.")
        return self


class StorageSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    revision: int = 0
    destinations: list[Destination] = Field(default_factory=list)
    local: str = ""
    worker: str = ""
    cloud: str = ""
    replicate: str = ""
    vast: str = ""
    workers: dict[str, str] = Field(default_factory=dict)

    def destination(self, choice):
        return next((d for d in self.destinations if choice == d.name), None)

    @model_validator(mode="after")
    def validate_choices(self):
        if len({d.name for d in self.destinations}) != len(self.destinations):
            raise ValueError("Destination names must be unique.")
        for scope, choice in [
            *((key, getattr(self, key)) for key in ("local", "worker", "cloud", "replicate", "vast")),
            *(("worker", value) for value in self.workers.values()),
        ]:
            if choice in ("", "@environment"):
                continue
            if choice == "@return" and scope != "local":
                continue
            dest = self.destination(choice)
            if dest is None:
                raise ValueError("Select another default before removing a destination.")
            if dest.kind == "directory" and scope in ("cloud", "replicate"):
                raise ValueError("Replicate needs a durable output destination.")
        return self

    def label(self, provider, worker_id=None):
        choice = self.resolve(provider, worker_id)
        if choice == "@return":
            return "Return to orchestrator"
        dest = self.destination(choice)
        if dest is None:
            return ""
        if dest.kind == "hub":
            return f"Hub · {dest.repo}"
        if dest.kind == "s3":
            return f"s3://{dest.bucket}/{dest.path.strip('/')}"
        return dest.path

    def resolve(self, provider, worker_id=None):
        if worker_id and self.workers.get(worker_id):
            return self.workers[worker_id]
        if provider in ("local", "worker"):
            return getattr(self, provider)
        override = getattr(self, provider) if provider in ("replicate", "vast") else ""
        return override or self.cloud


class StorageConflict(ValueError):
    pass


class OutputStore(BaseSQLiteStore):
    def _init_schema(self):
        with self.transaction() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS output_settings (owner INTEGER PRIMARY KEY, settings TEXT, credentials TEXT)"
            )

    def read(self, owner):
        with self.transaction() as conn:
            row = conn.execute("SELECT settings FROM output_settings WHERE owner = ?", (owner,)).fetchone()
        return StorageSettings.model_validate_json(row[0]) if row else StorageSettings()

    def save(self, owner, settings):
        with self.transaction() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT settings, credentials FROM output_settings WHERE owner = ?", (owner,)).fetchone()
            current = StorageSettings.model_validate_json(row[0]) if row else StorageSettings()
            if settings.revision != current.revision:
                raise StorageConflict("Storage changed in another window. Reload before saving.")
            previous = json.loads(row[1]) if row else {}
            credentials = {}
            for dest in settings.destinations:
                if dest.kind != "s3":
                    continue
                if dest.access_key and dest.secret_key:
                    credentials[dest.name] = encrypt_credential(
                        json.dumps([dest.access_key.get_secret_value(), dest.secret_key.get_secret_value()]), tagged=True
                    )
                elif dest.name in previous and current.destination(dest.name) == dest:
                    credentials[dest.name] = previous[dest.name]
                else:
                    raise ValueError("New or changed S3 destinations require both access keys.")
            saved = settings.model_copy(update={"revision": current.revision + 1})
            conn.execute(
                "INSERT OR REPLACE INTO output_settings VALUES (?,?,?)",
                (owner, saved.model_dump_json(), json.dumps(credentials)),
            )
        return StorageSettings.model_validate(saved.model_dump())

    def keys(self, owner, destination):
        with self.transaction() as conn:
            row = conn.execute("SELECT settings, credentials FROM output_settings WHERE owner = ?", (owner,)).fetchone()
        if not row or StorageSettings.model_validate_json(row[0]).destination(destination.name) != destination:
            raise ValueError("Storage destination changed. Submit again to use the new settings.")
        return json.loads(decrypt_credential(json.loads(row[1])[destination.name]))


def apply_output_default(config, owner, provider, job_id, *, worker_id=None):
    """Apply a destination to a launch copy, leaving saved environments untouched."""
    from simpletuner.worker_artifacts import wants_worker_outputs

    if owner is None:
        return None
    normalized = {key.removeprefix("--"): value for key, value in config.items()}
    if (
        str(normalized.get("push_to_hub")).lower() in ("true", "1", "yes", "on")
        or normalized.get("publishing_config") not in (None, "", "None", [], {}, False)
        or wants_worker_outputs(config)
    ):
        return None
    settings = OutputStore().read(owner)
    choice = settings.resolve(provider, worker_id)
    if not choice or choice == "@environment":
        return None

    def set_option(name, value):
        config.pop(name, None)
        config["--" + name] = value

    if choice == "@return":
        if worker_id:
            set_option("return_worker_outputs", True)
        receipt = {"kind": "return", "name": "Return to orchestrator"}
    else:
        dest = settings.destination(choice)
        receipt = dest.model_dump()
        if dest.kind == "directory":
            from pathlib import Path

            set_option("output_dir", str(Path(dest.path) / job_id))
            return receipt
        if dest.kind == "hub":
            set_option("push_to_hub", True)
            set_option("push_checkpoints_to_hub", dest.checkpoints)
            set_option("hub_model_id", dest.repo)
        if dest.kind == "s3":
            target = {
                "provider": "s3",
                "name": dest.name,
                "bucket": dest.bucket,
                "base_path": "/".join(part for part in (dest.path.strip("/"), job_id) if part),
                "endpoint_url": dest.endpoint or None,
                "region": dest.region or None,
                "required": True,
                "managed_credentials": True,
                "checkpoints": dest.checkpoints,
                "validations": dest.validations,
            }
            set_option("publishing_config", [target])
            receipt["uri"] = "s3://" + dest.bucket + "/" + target["base_path"]
    if worker_id:
        set_option("output_dir", f"output/{job_id}")
    elif provider == "replicate":
        config.pop("output_dir", None)
        config.pop("--output_dir", None)
    return receipt


def output_credentials(owner, receipt):
    if not receipt or receipt["kind"] != "s3":
        return {}
    access, secret = OutputStore().keys(owner, Destination.model_validate({k: v for k, v in receipt.items() if k != "uri"}))
    return {"SIMPLETUNER_OUTPUT_ACCESS_KEY": access, "SIMPLETUNER_OUTPUT_SECRET_KEY": secret}
