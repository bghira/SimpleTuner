"""Probe the worker's own Hub access and run one batch from verified checkpoint snapshots."""

import asyncio
import hashlib
import json
import logging
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

import httpx
from filelock import FileLock

from simpletuner.checkpoint_storage import is_checkpoint_name, verified_members
from simpletuner.helpers.utils.checkpoint_manager import CheckpointManager
from simpletuner.worker_artifacts import ARTIFACT_CHUNK_BYTES
from simpletuner.worker_throughput import IO_TIMEOUT, gigabits_per_second

logger = logging.getLogger(__name__)


def _access(repo, revision):
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError, OfflineModeIsEnabled

    try:
        root = Path(
            snapshot_download(repo, revision=revision, local_files_only=True, allow_patterns=["*.safetensors", "*.bin"])
        )
        if any(root.rglob("*.safetensors")) or any(root.rglob("*.bin")):
            return "cached"
    except LocalEntryNotFoundError:
        pass
    try:
        api = HfApi()
        api.auth_check(repo)
        api.model_info(repo, revision=revision, timeout=IO_TIMEOUT)
        return "accessible"
    except (HfHubHTTPError, OfflineModeIsEnabled, httpx.HTTPError):
        return "unavailable"


def _client(config):
    return httpx.Client(
        base_url=f"{config.orchestrator_url}/api/workers/inference/",
        headers={"X-Worker-Token": config.worker_token},
        timeout=60,
    )


def check(config, event):
    try:
        with _client(config) as client:
            request_id = event["request_id"]
            start = monotonic()
            sample = client.get(f"probe/{request_id}", timeout=IO_TIMEOUT).raise_for_status()
            rate = gigabits_per_second(len(sample.content), monotonic() - start)
            access = _access(event["repo"], event["revision"])
            client.post("probe", json={"request_id": request_id, "access": access, "gbps": rate}).raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("Inference check failed: %s", type(exc).__name__)


def _cache_checkpoint(client, session_id, name, entries, cancelled, advance):
    from huggingface_hub.constants import HF_HUB_CACHE

    if not entries or not is_checkpoint_name(name):
        raise ValueError("Missing checkpoint files.")
    for _, entry in entries:
        parts = entry["path"].split("/")
        if parts[0] != name or len(parts) < 2 or any(p in {"", ".", ".."} or "\\" in p for p in parts):
            raise ValueError("Invalid checkpoint path.")
    revision = hashlib.sha256(json.dumps([item for _, item in entries], sort_keys=True).encode()).hexdigest()
    cache = Path(os.environ.get("HF_HUB_CACHE", HF_HUB_CACHE)).expanduser().resolve()
    snapshots = cache / "models--simpletuner-local--checkpoints" / "snapshots"
    target = snapshots / revision
    if target.resolve() != target:
        raise ValueError("Checkpoint cache cannot be a symlink.")
    snapshots.mkdir(mode=0o700, parents=True, exist_ok=True)

    def receive(indexed):
        index, entry = indexed
        path = staging / entry["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        if cancelled.is_set():
            raise InterruptedError
        with client.stream("GET", f"{session_id}/file/{index}") as response, path.open("xb") as output:
            response.raise_for_status()
            for chunk in response.iter_bytes(chunk_size=ARTIFACT_CHUNK_BYTES):
                if cancelled.is_set():
                    raise InterruptedError
                output.write(chunk)
                digest.update(chunk)
                advance(len(chunk))
        if digest.hexdigest() != entry["sha256"] or path.stat().st_size != entry["size"]:
            raise ValueError("Checkpoint checksum mismatch.")

    lock = cache / ".locks" / f"inference-{revision}.lock"
    lock.parent.mkdir(exist_ok=True)
    with FileLock(lock, timeout=60):
        if target.exists():
            members = verified_members(target / name)
            if {f"{name}/{item}" for item in members} != {entry["path"] for _, entry in entries}:
                raise ValueError("Cached checkpoint manifest changed.")
            for _, entry in entries:
                with (target / entry["path"]).open("rb") as handle:
                    if hashlib.file_digest(handle, "sha256").hexdigest() != entry["sha256"]:
                        raise ValueError("Cached checkpoint checksum mismatch.")
            return target / name, True
        with TemporaryDirectory(dir=cache, prefix=".inference-") as temp:
            staging = Path(temp)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(receive, entries))
            if cancelled.is_set():
                raise InterruptedError
            CheckpointManager(temp).write_guard(str(staging / name))
            verified_members(staging / name)
            staging.rename(target)
    return target / name, False


def _outputs(client, session_id, directory):
    sent = 0
    for sidecar in directory.glob("*/*.*.json"):
        media = sidecar.with_suffix("")
        if media.suffix not in (".png", ".mp4"):
            continue
        with media.open("rb") as handle:
            client.post(
                f"{session_id}/output", data={"metadata": sidecar.read_text()}, files={"media": handle}
            ).raise_for_status()
        sent += 1
    if not sent:
        raise ValueError("Inference produced no media.")


async def run(config, event):
    session_id = event["job_id"]
    payload = event["payload"]
    transferred = 0
    mutex = threading.Lock()
    cancelled = threading.Event()

    def advance(size):
        nonlocal transferred
        with mutex:
            transferred += size

    with _client(config) as client, TemporaryDirectory(prefix="inference-") as temp:

        async def report(status, **values):
            response = await asyncio.to_thread(client.post, f"{session_id}/status", json={"status": status, **values})
            response.raise_for_status()

        root = Path(temp)
        directory = root / session_id
        directory.mkdir()
        process = None
        failure = "Checkpoint transfer failed. Check the worker cache and available space."
        try:
            cache_hit = True
            for name in payload["checkpoint_names"]:
                entries = [(i, entry) for i, entry in enumerate(event["manifest"]) if entry["path"].startswith(name + "/")]
                copy = asyncio.create_task(
                    asyncio.to_thread(_cache_checkpoint, client, session_id, name, entries, cancelled, advance)
                )
                try:
                    while not copy.done():
                        await asyncio.wait([copy], timeout=1)
                        if not copy.done():
                            await report("transferring", transferred=transferred)
                    path, cached = copy.result()
                finally:
                    cancelled.set()
                    await asyncio.gather(copy, return_exceptions=True)
                    cancelled.clear()
                cache_hit &= cached
                (root / name).symlink_to(path, target_is_directory=True)
            await report("loading", transferred=transferred, cache_hit=cache_hit)
            failure = "Worker inference failed. Check the model configuration and worker logs."
            payload.update(job_id=session_id, session_dir=str(directory))
            settings = payload["trainer_config"]
            settings["output_dir"] = str(root)
            # The trainer parser requires a dataloader file even for prompt-only inference.
            dataloader = root / "dataloader.json"
            dataloader.write_text("[]")
            settings["data_backend_config"] = str(dataloader)
            if settings.get("lora_type") == "lycoris":
                settings["lycoris_config"] = str(root / payload["checkpoint_names"][0] / "lycoris_config.json")
            request = root / "request.json"
            request.write_text(json.dumps(payload))
            env = os.environ.copy()
            if ids := event.get("gpu_ids"):
                mask = env.get("CUDA_VISIBLE_DEVICES")
                env["CUDA_VISIBLE_DEVICES"] = mask.split(",")[ids[0]].strip() if mask is not None else str(ids[0])
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "simpletuner.worker_inference", str(request), env=env
            )
            state_path = directory / "session.json"
            while process.returncode is None:
                await asyncio.sleep(1)
                if state_path.exists():
                    state = json.loads(state_path.read_text())
                    if state["status"] in ("loading", "running"):
                        await report(state["status"], completed_prompts=state["completed_prompts"])
            if process.returncode or not state_path.exists():
                raise RuntimeError(f"Inference process exited with {process.returncode}")
            state = json.loads(state_path.read_text())
            if state["status"] != "completed":
                raise RuntimeError("Incomplete generation")
            failure = "Could not return the generated media to the orchestrator."
            await report("returning", completed_prompts=state["completed_prompts"])
            await asyncio.to_thread(_outputs, client, session_id, directory)
            await report("completed")
        except (asyncio.CancelledError, Exception) as exc:
            if process and process.returncode is None:
                process.terminate()
                try:
                    await asyncio.wait_for(process.wait(), 15)
                except TimeoutError:
                    process.kill()
                    await process.wait()
            if isinstance(exc, asyncio.CancelledError):
                await report("cancelled")
                raise
            logger.exception("Checkpoint inference failed")
            await report("failed", message=failure)


if __name__ == "__main__":
    from simpletuner.inference import run_checkpoint_inference

    run_checkpoint_inference(SimpleNamespace(**json.loads(Path(sys.argv[1]).read_text()), should_abort=lambda: False))
