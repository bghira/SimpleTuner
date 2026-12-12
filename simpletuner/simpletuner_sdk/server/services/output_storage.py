"""Account-scoped destinations for training outputs."""

import json
from pathlib import Path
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
    hub_token: SecretStr | None = Field(None, exclude=True)
    access_key: SecretStr | None = Field(None, exclude=True)
    secret_key: SecretStr | None = Field(None, exclude=True)

    @model_validator(mode="after")
    def validate_destination(self):
        if self.kind == "directory" and not self.path:
            raise ValueError("Enter an output directory.")
        if self.kind == "hub":
            from huggingface_hub.utils import validate_repo_id

            validate_repo_id(self.repo)
        elif self.hub_token:
            raise ValueError("Only Hugging Face destinations take a Hub token.")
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
                if dest.kind == "hub":
                    if dest.hub_token:
                        token = dest.hub_token.get_secret_value().strip()
                        if not token:
                            raise ValueError("Enter a Hugging Face write token.")
                        credentials[dest.name] = encrypt_credential(json.dumps([token]), tagged=True)
                    elif current.destination(dest.name) == dest and dest.name in previous:
                        credentials[dest.name] = previous[dest.name]
                    continue
                if dest.kind != "s3":
                    continue
                if dest.access_key and dest.secret_key:
                    keys = [dest.access_key.get_secret_value().strip(), dest.secret_key.get_secret_value().strip()]
                    if not all(keys):
                        raise ValueError("Enter both S3 credentials.")
                    credentials[dest.name] = encrypt_credential(json.dumps(keys), tagged=True)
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
        credential = json.loads(row[1]).get(destination.name)
        if not credential:
            raise ValueError("Missing publishing credentials.")
        return json.loads(decrypt_credential(credential))


def apply_output_default(config, owner, provider, job_id, *, worker_id=None, settings=None):
    """Apply a destination to a launch copy, leaving saved environments untouched."""
    from simpletuner.worker_artifacts import wants_worker_outputs

    if owner is None:
        return None
    normalized = {key.removeprefix("--"): value for key, value in config.items()}
    if not worker_id and (
        str(normalized.get("push_to_hub")).lower() in ("true", "1", "yes", "on")
        or normalized.get("publishing_config") not in (None, "", "None", [], {}, False)
        or wants_worker_outputs(config)
    ):
        return None
    settings = settings or OutputStore().read(owner)
    choice = settings.resolve(provider, worker_id)
    if not choice or choice == "@environment":
        if worker_id and wants_worker_outputs(config):
            choice = "@return"
        else:
            return None
    if worker_id:
        for key in ("push_to_hub", "push_checkpoints_to_hub", "publishing_config", "return_worker_outputs"):
            config.pop(key, None)
            config.pop("--" + key, None)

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


def worker_delivery(owner, receipt, workers):
    if not receipt or receipt["kind"] not in ("hub", "s3"):
        return {}
    if any(worker.user_id != owner for worker in workers):
        raise StorageConflict("Publishing credentials require workers owned by the submitting user.")
    try:
        if receipt["kind"] == "hub":
            (token,) = OutputStore().keys(owner, Destination.model_validate(receipt))
            return {"hf_token": token}
        return {"output_credentials": output_credentials(owner, receipt)}
    except ValueError as exc:
        raise StorageConflict("Check the saved target and its publishing credentials in Storage.") from exc


def prepare_worker_output(config, owner, workers, job_id):
    """Pin a non-secret delivery plan before queueing or starting a paid instance."""
    from .webui_state import WebUIStateStore

    lead = workers[0]
    provider = lead.provider or "worker"
    settings = OutputStore().read(owner)
    choice = settings.resolve(provider, lead.worker_id)
    original_dir = config.get("--output_dir") or config.get("output_dir")
    receipt = apply_output_default(config, owner, provider, job_id, worker_id=lead.worker_id, settings=settings)
    if not receipt and provider == "worker" and choice == "@environment" and original_dir:
        receipt = {"kind": "environment", "name": "Training configuration"}
    if not receipt or (receipt["kind"] == "directory" and provider != "worker"):
        raise StorageConflict("Choose where to save this worker’s training results before launching.")
    if receipt["kind"] == "return":
        root = Path(WebUIStateStore().get_defaults_bundle()["resolved"]["output_dir"]).expanduser().resolve()
        output = (root / Path(original_dir or ".").expanduser()).resolve()
        if not output.is_relative_to(root):
            raise StorageConflict("Choose an output directory under the server output root or a publishing target.")
        from tempfile import TemporaryDirectory

        try:
            output.mkdir(mode=0o700, parents=True, exist_ok=True)
            with TemporaryDirectory(dir=output):
                pass
        except OSError as exc:
            raise StorageConflict(
                "The server cannot write to the output directory. Check permissions or choose a publishing target."
            ) from exc
        receipt["return_root"] = str(output)
    worker_delivery(owner, receipt, workers)
    return receipt
