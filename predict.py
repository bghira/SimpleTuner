"""Cog predictor entrypoint using the SimpleTuner trainer directly."""

import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, suppress
from functools import cached_property
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse

_SOURCE_ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_SOURCE_ROOT))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("FAISS_OPT_LEVEL", "generic")
if pathlib.Path("/usr/local/cuda/bin/nvcc").is_file():
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    os.environ["PATH"] = os.pathsep.join((os.environ["CUDA_HOME"] + "/bin", os.environ["PATH"]))

from cog import BasePredictor, Input, Path, Secret

os.environ.setdefault("SIMPLETUNER_DISABLE_COLORS", "1")
os.environ["HF_ENDPOINT"] = "https://huggingface.co"
os.environ["HUGGINGFACE_HUB_ENDPOINT"] = "https://huggingface.co"


@contextmanager
def output_credentials(access, secret):
    keys = ("SIMPLETUNER_OUTPUT_ACCESS_KEY", "SIMPLETUNER_OUTPUT_SECRET_KEY")
    if not (access and secret):
        yield
        return
    previous = {key: os.getenv(key) for key in keys}
    try:
        os.environ[keys[0]] = access.get_secret_value()
        os.environ[keys[1]] = secret.get_secret_value()
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _stage_worker_inputs(spec: str, directory: pathlib.Path) -> None:
    """Stage a digest-pinned R2 TAR in a new worker's private input directory."""
    import hashlib
    import tarfile

    import requests

    data = json.loads(spec)
    url = data["url"]
    parsed = urlparse(url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or not parsed.hostname.endswith(".r2.cloudflarestorage.com")
        or parsed.username is not None
        or parsed.port is not None
        or parsed.fragment
    ):
        raise ValueError("Worker inputs require a signed Cloudflare R2 HTTPS URL.")
    h = hashlib.sha256()
    with tempfile.TemporaryFile(dir=directory) as staging:
        try:
            with requests.get(url, stream=True, allow_redirects=False, timeout=(15, 90)) as response:
                if response.status_code != 200:
                    raise ValueError(f"Worker input download failed (HTTP {response.status_code}).")
                for chunk in response.iter_content(4 * 1024 * 1024):
                    h.update(chunk)
                    staging.write(chunk)
        except requests.RequestException:
            raise ValueError("Worker input download interrupted.") from None
        if h.hexdigest() != data["sha256"]:
            raise ValueError("Worker input archive failed SHA-256 verification.")
        staging.seek(0)
        target = directory / "inputs"
        target.mkdir(mode=0o700)
        with tarfile.open(fileobj=staging, mode="r:") as archive:
            for entry in archive:
                path = pathlib.PurePosixPath(entry.name)
                if (
                    not entry.isfile()
                    or entry.issparse()
                    or path.is_absolute()
                    or ".." in path.parts
                    or path.suffix not in {".json", ".safetensors", ".tar", ".parquet"}
                ):
                    raise ValueError("Only regular dataset and safetensors files are allowed in worker inputs.")
                archive.extract(entry, path=target, filter="data")


class Predictor(BasePredictor):
    @cached_property
    def runner(self):
        """Only direct training predictions need a trainer in the Cog process."""
        from simpletuner.cog import SimpleTunerCogRunner

        return SimpleTunerCogRunner()

    def _parse_json_or_path(self, value: str, param_name: str) -> Tuple[Optional[pathlib.Path], Optional[dict]]:
        """Parse a string as either inline JSON or a file path.

        Returns (path, None) if it's a file path, or (None, dict) if it's inline JSON.
        """
        value = value.strip()

        # Try parsing as JSON first
        if value.startswith("{") or value.startswith("["):
            try:
                parsed = json.loads(value)
                return None, parsed
            except json.JSONDecodeError as e:
                raise ValueError(f"{param_name} looks like JSON but failed to parse: {e}")

        # Treat as file path
        path = pathlib.Path(value)
        if not path.exists():
            raise FileNotFoundError(f"{param_name} file not found: {value}")
        return path, None

    def _materialize_remote_init_lora(self, config: Dict[str, Any], token: Optional[str]) -> None:
        key = next((candidate for candidate in ("--init_lora", "init_lora") if config.get(candidate)), None)
        if key is None:
            return

        value = str(config[key])
        parsed = urlparse(value)
        if parsed.scheme not in ("http", "https"):
            return
        if parsed.netloc not in ("huggingface.co", "www.huggingface.co"):
            raise ValueError("Remote init_lora URLs must use huggingface.co.")
        if not token:
            raise ValueError("hf_token is required when init_lora is a Hugging Face URL.")

        parts = [unquote(part) for part in parsed.path.strip("/").split("/")]
        if len(parts) < 5 or parts[2] != "resolve":
            raise ValueError("Hugging Face init_lora URLs must use /<owner>/<repo>/resolve/<revision>/<filename>.")

        from huggingface_hub import hf_hub_download

        config[key] = hf_hub_download(
            repo_id="/".join(parts[:2]),
            revision=parts[3],
            filename="/".join(parts[4:]),
            token=token,
        )

    @staticmethod
    def _run_worker(
        url: str,
        token: str,
        name: str | None,
        address: str | None,
        *,
        relay_token: str | None = None,
        max_lifetime: str | None = None,
        inputs: str | None = None,
    ) -> str:
        deadline = None
        if max_lifetime is not None:
            started = time.monotonic()
            from simpletuner.worker_protocol import parse_worker_lifetime

            deadline = started + parse_worker_lifetime(max_lifetime)
        parsed = urlparse(url)
        if (
            parsed.scheme not in ({"https"} if relay_token else {"https", "http"})
            or not parsed.hostname
            or parsed.username is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Use a worker endpoint without credentials, query or fragment. Cloudflare requires HTTPS.")
        env = os.environ.copy()
        for key in (
            "SIMPLETUNER_ORCHESTRATOR_URL",
            "SIMPLETUNER_WORKER_TRANSPORT",
            "SIMPLETUNER_CF_RELAY_TOKEN",
            "SIMPLETUNER_CF_RELAY_URL",
            "SIMPLETUNER_WORKER_ID",
            "SIMPLETUNER_WORKER_TOKEN_FILE",
            "SIMPLETUNER_WORKER_UPDATE_CHECKOUT",
            "SIMPLETUNER_WORKER_PERSISTENT",
            "SIMPLETUNER_WORKER_NAME",
            "SIMPLETUNER_WORKER_ADDRESS",
        ):
            env.pop(key, None)
        env["SIMPLETUNER_SKIP_TORCH"] = "1"
        env["SIMPLETUNER_COG_WORKER"] = "1"
        if relay_token:
            env.update(
                SIMPLETUNER_WORKER_TRANSPORT="cloudflare",
                SIMPLETUNER_CF_RELAY_URL=url.rstrip("/"),
                SIMPLETUNER_CF_RELAY_TOKEN=relay_token,
            )
        else:
            env["SIMPLETUNER_ORCHESTRATOR_URL"] = url.rstrip("/")
        env["SIMPLETUNER_WORKER_TOKEN"] = token
        if name:
            env["SIMPLETUNER_WORKER_NAME"] = name
        if address:
            from simpletuner.worker_protocol import normalize_worker_address

            env["SIMPLETUNER_WORKER_ADDRESS"] = normalize_worker_address(address)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(_SOURCE_ROOT), env.get("PYTHONPATH"))))
        with tempfile.TemporaryDirectory(prefix="simpletuner-cog-worker-") as directory:
            if inputs is not None:
                _stage_worker_inputs(inputs, pathlib.Path(directory))
            command = [sys.executable, "-m", "simpletuner.worker_agent"]
            if deadline is not None:
                remaining = int(deadline - time.monotonic())
                if remaining < 1:
                    raise ValueError("Worker lifetime elapsed during input preparation.")
                command.extend(["--max-lifetime", f"{remaining}s"])
            process = subprocess.Popen(
                command,
                env=env,
                cwd=directory,
                start_new_session=True,
            )
            try:
                exit_code = process.wait()
            except BaseException:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                raise
        if exit_code != 0:
            raise RuntimeError(f"SimpleTuner worker process exited with code {exit_code}.")
        return "SimpleTuner worker stopped."

    def predict(
        self,
        images: Optional[Path] = Input(
            description="Zip or tar archive of training images. Not required if dataloader_json points to external data.",
            default=None,
        ),
        config_json: Optional[str] = Input(
            description=(
                "Training config as JSON or a path. Defaults to config/config.json if present. "
                "Agent automation runs only on the SimpleTuner orchestrator."
            ),
            default=None,
        ),
        dataloader_json: Optional[str] = Input(
            description="Multidatabackend config: either a JSON string or path to file. If not provided, auto-generated from images.",
            default=None,
        ),
        max_train_steps: Optional[int] = Input(
            description="Override --max_train_steps for quicker Cog runs.",
            default=None,
        ),
        # S3 publishing options (override config)
        s3_bucket: Optional[str] = Input(
            description="S3-compatible bucket for publishing checkpoints (overrides config).",
            default=None,
        ),
        s3_region: Optional[str] = Input(
            description="S3 region (optional).",
            default=None,
        ),
        s3_endpoint_url: Optional[str] = Input(
            description="Custom S3 endpoint URL (for non-AWS providers like Backblaze B2, Cloudflare R2).",
            default=None,
        ),
        s3_base_path: Optional[str] = Input(
            description="Prefix inside the bucket (defaults to simpletuner/{job_id}).",
            default=None,
        ),
        s3_public_base_url: Optional[str] = Input(
            description="Public base URL to build shareable links (optional).",
            default=None,
        ),
        s3_access_key: Optional[Secret] = Input(
            description="S3 access key (leave blank to use IAM/instance roles).",
            default=None,
        ),
        s3_secret_key: Optional[Secret] = Input(
            description="S3 secret key (leave blank to use IAM/instance roles).",
            default=None,
        ),
        # HuggingFace Hub publishing options (override config)
        hub_model_id: Optional[str] = Input(
            description="HuggingFace Hub repo ID (e.g., 'username/my-lora') - overrides config.",
            default=None,
        ),
        hf_token: Optional[Secret] = Input(
            description="Hugging Face token for model downloads and Hub publishing.",
            default=None,
        ),
        lycoris_config: Optional[str] = Input(
            description="LyCORIS config: either a JSON string or path to lycoris_config.json. Required when lora_type is 'lycoris'.",
            default=None,
        ),
        worker_orchestrator_url: Optional[str] = Input(
            description="Start this prediction as an ephemeral worker connected to this orchestrator URL.",
            default=None,
        ),
        worker_relay_url: Optional[str] = Input(
            description="Cloudflare relay HTTPS URL for an outbound worker connection.",
            default=None,
        ),
        worker_relay_token: Optional[Secret] = Input(
            description="Cloudflare relay worker secret for this prediction.",
            default=None,
        ),
        worker_token: Optional[Secret] = Input(
            description="Private SimpleTuner enrollment credential for this worker prediction.",
            default=None,
        ),
        worker_name: Optional[str] = Input(
            description="Optional worker name shown in the orchestrator.",
            default=None,
        ),
        worker_address: Optional[str] = Input(
            description="Optional hostname or private IP peers can reach for distributed training.",
            default=None,
        ),
        worker_max_lifetime: Optional[str] = Input(
            description="Checkpoint and drain a persistent worker after this duration, including input staging (e.g. 5.95h).",
            default=None,
        ),
        worker_input_archive: Optional[Secret] = Input(
            description="JSON with a signed R2 TAR url and sha256. Worker jobs can read data and weights under inputs/.",
            default=None,
        ),
        return_logs: bool = Input(
            description="Print the tail of debug.log to Cog output.",
            default=True,
        ),
    ) -> str:
        """Launch a SimpleTuner training job and return the output location."""

        worker_inputs = (
            worker_orchestrator_url,
            worker_token,
            worker_name,
            worker_address,
            worker_relay_url,
            worker_relay_token,
            worker_max_lifetime,
            worker_input_archive,
        )
        if any(value is not None for value in worker_inputs):
            if worker_relay_url is not None or worker_relay_token is not None:
                if worker_orchestrator_url is not None:
                    raise ValueError("Choose one worker connection, either Cloudflare or a direct orchestrator URL.")
                if not worker_relay_url or worker_relay_token is None or not worker_relay_token.get_secret_value():
                    raise ValueError("Cloudflare workers require both worker_relay_url and worker_relay_token.")
            if (
                not (worker_orchestrator_url or worker_relay_url)
                or worker_token is None
                or not worker_token.get_secret_value()
            ):
                raise ValueError("Worker predictions require both a connection URL and worker_token.")
            if any(
                value is not None
                for value in (
                    images,
                    config_json,
                    dataloader_json,
                    max_train_steps,
                    s3_bucket,
                    s3_region,
                    s3_endpoint_url,
                    s3_base_path,
                    s3_public_base_url,
                    s3_access_key,
                    s3_secret_key,
                    hub_model_id,
                    hf_token,
                    lycoris_config,
                )
            ):
                raise ValueError("Worker predictions get their training configuration from the orchestrator.")
            options = {}
            if worker_relay_token is not None:
                options["relay_token"] = worker_relay_token.get_secret_value()
            if worker_max_lifetime is not None:
                options["max_lifetime"] = worker_max_lifetime
            if worker_input_archive is not None:
                options["inputs"] = worker_input_archive.get_secret_value()
            return self._run_worker(
                worker_relay_url or worker_orchestrator_url,
                worker_token.get_secret_value(),
                worker_name,
                worker_address,
                **options,
            )

        token_value = hf_token.get_secret_value() if hf_token else None
        dataset_archive = pathlib.Path(images) if images else None

        # Parse config_json - can be JSON string or file path
        config_path = None
        config_dict = None
        if config_json:
            config_path, config_dict = self._parse_json_or_path(config_json, "config_json")
            if config_dict is not None:
                self._materialize_remote_init_lora(config_dict, token_value)

        # Parse dataloader_json - can be JSON string or file path
        dataloader_path = None
        dataloader_dict = None
        if dataloader_json:
            dataloader_path, dataloader_dict = self._parse_json_or_path(dataloader_json, "dataloader_json")

        # Parse lycoris_config - can be JSON string or file path
        lycoris_config_path = None
        if lycoris_config:
            lycoris_path, lycoris_dict = self._parse_json_or_path(lycoris_config, "lycoris_config")
            if lycoris_dict is not None:
                # Write inline JSON to disk
                lycoris_config_path = pathlib.Path("config") / "cog" / "lycoris_config.json"
                lycoris_config_path.parent.mkdir(parents=True, exist_ok=True)
                with lycoris_config_path.open("w", encoding="utf-8") as handle:
                    json.dump(lycoris_dict, handle, indent=2)
            else:
                lycoris_config_path = lycoris_path

        # Build config overrides for publishing
        config_overrides: Dict[str, Any] = {}

        # LyCORIS config
        if lycoris_config_path:
            config_overrides["--lycoris_config"] = str(lycoris_config_path)

        # S3 publishing config
        publishing_config: Optional[List[Dict[str, Any]]] = None
        if s3_bucket:
            s3_access_value = s3_access_key.get_secret_value() if s3_access_key else None
            s3_secret_value = s3_secret_key.get_secret_value() if s3_secret_key else None
            publishing_config = self._build_s3_publishing_config(
                bucket=s3_bucket,
                base_path=s3_base_path,
                region=s3_region,
                endpoint_url=s3_endpoint_url,
                access_key=s3_access_value,
                secret_key=s3_secret_value,
                public_base_url=s3_public_base_url,
            )
            config_overrides["publishing_config"] = publishing_config

        # HuggingFace Hub publishing config
        hub_destination = None
        if hub_model_id:
            if not token_value:
                raise ValueError("hf_token is required when using hub_model_id for HuggingFace Hub publishing.")
            from simpletuner.helpers.publishing.hub_destination import HubModelDestination

            # Override HF_ENDPOINT to bypass Replicate's proxy for Hub uploads
            os.environ["HF_ENDPOINT"] = "https://huggingface.co"
            hub_destination = HubModelDestination.resolve(hub_model_id, token=token_value)
            config_overrides["--push_to_hub"] = True
            config_overrides["--hub_model_id"] = hub_destination.repo_id
            config_overrides["--push_checkpoints_to_hub"] = (config_dict or {}).get("--push_checkpoints_to_hub", True)

        # Start the webhook receiver to capture training events in Cog logs
        from simpletuner.cog import CogWebhookReceiver

        with CogWebhookReceiver() as webhook_receiver, output_credentials(s3_access_key, s3_secret_key):
            webhook_config = [CogWebhookReceiver.build_webhook_config(webhook_receiver.url)]

            run_result = self.runner.run(
                dataset_archive=dataset_archive,
                hf_token=token_value,
                base_config_path=config_path,
                base_config_dict=config_dict,
                dataloader_config_path=dataloader_path,
                dataloader_config_dict=dataloader_dict,
                config_overrides=config_overrides,
                max_train_steps=max_train_steps,
                webhook_config=webhook_config,
            )

        if return_logs:
            log_tail = self.runner.read_debug_log()
            if log_tail:
                print("\n=== debug.log tail ===")
                print(log_tail[-5000:])

        # Build output URL based on publishing destination
        if s3_bucket and publishing_config:
            path_prefix = publishing_config[0].get("base_path", "").lstrip("/")
            if s3_public_base_url:
                output_url = f"{s3_public_base_url.rstrip('/')}/{path_prefix}"
            elif s3_endpoint_url:
                output_url = f"{s3_endpoint_url.rstrip('/')}/{s3_bucket}/{path_prefix}"
            else:
                output_url = f"s3://{s3_bucket}/{path_prefix}"
            print(f"\nCheckpoints published to: {output_url}")
        elif hub_destination:
            output_url = hub_destination.url
            print(f"\nModel published to: {output_url}")
        else:
            # Publishing configured via config_json
            output_url = f"Training complete. Output: {run_result['output_dir']}"
            print(f"\n{output_url}")

        return output_url

    @staticmethod
    def _build_s3_publishing_config(
        *,
        bucket: str,
        base_path: Optional[str] = None,
        region: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        access_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        public_base_url: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Build S3 publishing config for SimpleTuner."""
        path_prefix = base_path or "simpletuner"
        entry: Dict[str, Any] = {
            "provider": "s3",
            "bucket": bucket,
            "base_path": path_prefix,
        }
        if region:
            entry["region"] = region
        if endpoint_url:
            entry["endpoint_url"] = endpoint_url
        if access_key:
            entry["access_key"] = access_key
        if secret_key:
            entry["secret_key"] = secret_key
        if public_base_url:
            entry["public_base_url"] = public_base_url
        return [entry]
