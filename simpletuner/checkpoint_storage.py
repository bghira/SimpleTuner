"""Read and commit complete trainer checkpoints independently of model exports."""

import json
import re
import shutil
from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

from simpletuner.helpers.utils.checkpoint_manager import (
    CHECKPOINT_GUARD_FILENAME,
    CHECKPOINT_MANIFEST_FILENAME,
    CheckpointManager,
)

_NAME = re.compile(r"checkpoint-([0-9]+)(?:-[a-zA-Z0-9_.-]+)?")


def is_checkpoint_name(name: str) -> bool:
    return bool(_NAME.fullmatch(name)) and not name.endswith("-tmp")


def checkpoint_members(manifest: dict) -> list[str]:
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, list) or not files:
        raise ValueError("Remote checkpoint manifest must list its files.")
    for entry in files:
        if (
            not isinstance(entry, str)
            or "\\" in entry
            or any(part in {"", ".", ".."} for part in entry.split("/"))
            or entry in {CHECKPOINT_MANIFEST_FILENAME, CHECKPOINT_GUARD_FILENAME, f"{CHECKPOINT_GUARD_FILENAME}.tmp"}
        ):
            raise ValueError("Remote checkpoint manifest includes an unsafe or reserved path.")
    if len(set(files)) != len(files):
        raise ValueError("Remote checkpoint manifest lists duplicate files.")
    return files


def verified_members(path: Path) -> list[str]:
    manager = CheckpointManager(str(path.parent))
    if not is_checkpoint_name(path.name) or path.is_symlink() or not manager.has_guard(path.name):
        raise ValueError("Only completed checkpoints can be used for worker recovery.")
    root = path.resolve()
    manifest_path = root / CHECKPOINT_MANIFEST_FILENAME
    if manifest_path.is_symlink():
        raise ValueError("Checkpoint manifest cannot be a symlink.")
    members = checkpoint_members(manager.load_manifest(str(path)))
    for member in members:
        item = root / member
        if item.resolve() != item or not item.is_file():
            raise ValueError("Checkpoint contains a missing or symlinked manifest member.")
    valid, reason = manager.validate_checkpoint(path.name)
    if not valid:
        raise ValueError(reason)
    return [*members, CHECKPOINT_MANIFEST_FILENAME]


class CheckpointStore(ABC):
    """A run-scoped store. The manifest commits a complete set of trainer files."""

    @abstractmethod
    def names(self) -> Iterable[str]: ...

    @abstractmethod
    def write(self, checkpoint: Path): ...

    @abstractmethod
    def _read(self, name: str, destination: Path) -> None: ...

    def select(self, requested: str) -> str:
        names = [name for name in self.names() if is_checkpoint_name(name)]
        if requested == "latest" and names:
            return max(names, key=lambda name: (int(_NAME.fullmatch(name)[1]), name))
        if requested not in names:
            raise ValueError(
                f"Checkpoint '{requested}' is unavailable in the selected run. Choose another checkpoint or start from scratch."
            )
        return requested

    def read(self, requested: str, directory: Path) -> Path:
        name = self.select(requested)
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / name
        if destination.exists() or destination.is_symlink():
            raise ValueError("The resume checkpoint directory already exists.")
        with TemporaryDirectory(dir=directory) as staging:
            path = Path(staging) / name
            self._read(name, path)
            CheckpointManager(staging).write_guard(str(path))
            verified_members(path)
            path.rename(destination)
        return destination


class LocalCheckpointStore(CheckpointStore):
    def __init__(self, root: Path):
        self.root = root

    def names(self):
        manager = CheckpointManager(str(self.root))
        return [
            item["name"]
            for item in manager.list_checkpoints(include_metadata=False, require_directory=True)
            if manager.has_guard(item["name"])
        ]

    def write(self, checkpoint):
        return LocalCheckpointStore(checkpoint.parent).read(checkpoint.name, self.root)

    def _read(self, name, destination):
        source = self.root / name
        for member in verified_members(source):
            target = destination / member
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / member, target)


class S3CheckpointStore(CheckpointStore):
    def __init__(self, provider):
        self.provider = provider

    def names(self):
        return self.provider.checkpoint_names()

    def verify_remote(self, name):
        self.provider.verify_checkpoint_prefix(self.provider.checkpoint_key(name))

    def write(self, checkpoint):
        return self.provider.publish_checkpoint(checkpoint)

    def _read(self, name, destination):
        self.provider.download_checkpoint(
            key_prefix=self.provider.checkpoint_key(name),
            local_dir=destination,
            manifest_filename=CHECKPOINT_MANIFEST_FILENAME,
        )


class HubCheckpointStore(CheckpointStore):
    def __init__(self, repo: str, job_id: str, token: str):
        from huggingface_hub import HfApi

        self.api = HfApi(token=token)
        self.repo = repo
        self.prefix = f"simpletuner-checkpoints/{job_id}"
        self.revision = None

    def names(self):
        self.revision = self.api.repo_info(self.repo).sha
        self.files = self.api.list_repo_files(self.repo, revision=self.revision)
        return [
            Path(file).parent.name
            for file in self.files
            if Path(file).name == CHECKPOINT_MANIFEST_FILENAME and str(Path(file).parent.parent) == self.prefix
        ]

    def verify_remote(self, name):
        prefix = f"{self.prefix}/{name}"
        manifest = self.api.hf_hub_download(
            repo_id=self.repo, filename=f"{prefix}/{CHECKPOINT_MANIFEST_FILENAME}", revision=self.revision
        )
        files = set(self.files)
        if any(f"{prefix}/{member}" not in files for member in checkpoint_members(json.loads(Path(manifest).read_bytes()))):
            raise ValueError("Checkpoint files are missing from the selected Hub revision.")

    def write(self, checkpoint):
        from huggingface_hub import CommitOperationAdd

        operations = [
            CommitOperationAdd(
                path_in_repo=f"{self.prefix}/{checkpoint.name}/{member}", path_or_fileobj=str(checkpoint / member)
            )
            for member in verified_members(checkpoint)
        ]
        self.api.create_commit(
            repo_id=self.repo, operations=operations, commit_message=f"Save {checkpoint.name} training state"
        )

    def _read(self, name, destination):
        def download(member):
            path = self.api.hf_hub_download(
                repo_id=self.repo, filename=f"{self.prefix}/{name}/{member}", revision=self.revision
            )
            target = destination / member
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            return target

        manifest = json.loads(download(CHECKPOINT_MANIFEST_FILENAME).read_text())
        for member in checkpoint_members(manifest):
            download(member)


class OrchestratorCheckpointStore(CheckpointStore):
    """The active assignment authorizes a single server-selected checkpoint."""

    def __init__(self, orchestrator, job_id, token, name):
        self.url = f"{orchestrator}/api/workers/job/{job_id}/resume-checkpoint"
        self.token = token
        self.name = name

    def names(self):
        return [self.name]

    @staticmethod
    def write(checkpoint):
        from simpletuner.worker_artifacts import archive_chunks

        return archive_chunks(checkpoint, members=verified_members(checkpoint))

    def _read(self, name, destination):
        import httpx

        from simpletuner.simpletuner_sdk.server.services.worker_artifact_store import install_worker_output

        archive = destination.parent / "resume.tar"
        with httpx.stream("GET", self.url, headers={"X-Worker-Token": self.token}, timeout=60) as response:
            response.raise_for_status()
            with archive.open("xb") as stream:
                for chunk in response.iter_bytes():
                    stream.write(chunk)
        install_worker_output(archive, destination.parent.resolve(), name)


def cloud_checkpoint_store(target, job_id, keys):
    if target["kind"] == "hub":
        return HubCheckpointStore(target["repo"], job_id, keys[0])
    from simpletuner.helpers.publishing.providers.s3 import S3PublishingProvider

    return S3CheckpointStore(
        S3PublishingProvider(
            {
                "bucket": target["bucket"],
                "endpoint_url": target["endpoint"] or None,
                "region": target.get("region") or None,
                "base_path": "/".join(part for part in (target["path"].strip("/"), job_id) if part),
                "access_key": keys[0],
                "secret_key": keys[1],
            }
        )
    )


def restore_worker_checkpoint(event, delivery, worker, directory):
    """Stage one selected checkpoint before starting any trainer processes."""
    plan = event["checkpoint_source"]
    kind = plan["kind"]
    if kind == "return":
        store = OrchestratorCheckpointStore(worker.orchestrator_url, event["job_id"], worker.worker_token, plan["name"])
    elif kind == "directory":
        store = LocalCheckpointStore(Path(plan["path"]).expanduser())
    elif source := event.pop("checkpoint_input", None):
        store = cloud_checkpoint_store(source["target"], plan["job_id"], source["keys"])
    elif kind == "hub":
        store = HubCheckpointStore(plan["repo"], plan["job_id"], event["hf_token"])
    elif kind == "s3":
        from simpletuner.helpers.publishing.providers.s3 import S3PublishingProvider

        (target,) = event["config"]["--publishing_config"]
        provider = S3PublishingProvider(
            {
                **target,
                "base_path": plan["prefix"],
                "managed_credentials": False,
                "access_key": delivery["SIMPLETUNER_OUTPUT_ACCESS_KEY"],
                "secret_key": delivery["SIMPLETUNER_OUTPUT_SECRET_KEY"],
            }
        )
        store = S3CheckpointStore(provider)
    else:
        raise ValueError("Unknown worker checkpoint storage target.")
    return store.read(plan["name"], directory)
