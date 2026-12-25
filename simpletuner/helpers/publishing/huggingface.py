import json
import logging
import os
import posixpath
from pathlib import Path

from huggingface_hub import HfApi

from simpletuner.helpers.data_backend.records import RECORD_FAMILIES
from simpletuner.helpers.models.qwen4 import QWEN4_FAMILIES
from simpletuner.helpers.publishing.metadata import save_model_card, save_training_config
from simpletuner.helpers.training.state_tracker import StateTracker
from simpletuner.helpers.training.validation_images import save_image_with_validation_format

logger = logging.getLogger(__name__)
from simpletuner.helpers.training.multi_process import should_log

if should_log():
    logger.setLevel(os.environ.get("SIMPLETUNER_LOG_LEVEL", "INFO"))
else:
    logger.setLevel("ERROR")


LORA_SAFETENSORS_FILENAME = "pytorch_lora_weights.safetensors"
EMA_SAFETENSORS_FILENAME = "ema_model.safetensors"
SLA_ATTENTION_FILENAME = "sla_attention.pt"
VALIDATION_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".jxl", ".gif"}
VALIDATION_VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".webm"}
VALIDATION_AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
VALIDATION_MEDIA_SUFFIXES = VALIDATION_IMAGE_SUFFIXES | VALIDATION_VIDEO_SUFFIXES | VALIDATION_AUDIO_SUFFIXES


def checkpoint_validation_files(output_dir: str, step: int) -> list[Path]:
    directory = Path(output_dir) / "validation_images"
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.glob(f"step_{step}_*")
        if path.suffix.lower() in VALIDATION_MEDIA_SUFFIXES and path.is_file()
    )


class HubManager:
    def __init__(self, config, model, repo_id: str = None):
        self.config = config
        self.model = model
        raw_repo_id = repo_id or self.config.hub_model_id or self.config.tracker_project_name
        self.repo_id = self._normalize_repo_id(raw_repo_id)
        self.hub_token = self._load_hub_token()
        self._hub_api = HfApi()
        self._create_repo()
        self.validation_prompts = None
        self.validation_shortnames = None
        self.collected_data_backend_str = None

    @staticmethod
    def _normalize_repo_id(repo_id: str | None) -> str | None:
        if not repo_id:
            return repo_id

        from urllib.parse import urlparse

        cleaned = repo_id.strip()
        parsed = urlparse(cleaned)
        if parsed.scheme and parsed.netloc:
            cleaned = parsed.path

        cleaned = cleaned.split("?", 1)[0].split("#", 1)[0].lstrip("/")
        if "huggingface.co/" in cleaned:
            cleaned = cleaned.split("huggingface.co/", 1)[1]
        if cleaned.startswith("huggingface.co"):
            cleaned = cleaned[len("huggingface.co") :].lstrip("/")
        return cleaned

    def _create_repo(self):
        if not self.config.push_to_hub:
            return
        self._repo_id = self._hub_api.create_repo(
            repo_id=self.repo_id,
            token=self.hub_token,
            exist_ok=True,
            private=self.config.model_card_private,
        ).repo_id

    def _repo_url(self, subpath: str | None = None) -> str:
        repo_id = getattr(self, "_repo_id", None) or self.repo_id
        if not repo_id:
            return ""
        base = f"https://huggingface.co/{repo_id}"
        if subpath:
            clean = subpath.strip("/")
            return f"{base}/tree/main/{clean}"
        return base

    @staticmethod
    def _path_in_repo(filename: str, repo_subfolder: str | None = None) -> str:
        clean_filename = filename.strip("/")
        if not repo_subfolder:
            return clean_filename
        return posixpath.join(repo_subfolder.strip("/"), clean_filename)

    def _vae_string(self):
        if "deepfloyd" in self.config.model_type:
            return "\nDeepFloyd Pixel diffusion (no VAE)."
        else:
            return f"\nVAE: {self.config.pretrained_vae_model_name_or_path}"

    def _resolved_prediction_type(self) -> str | None:
        configured = getattr(self.config, "prediction_type", None)
        if configured:
            return str(getattr(configured, "value", configured))
        model_prediction_type = getattr(self.model, "PREDICTION_TYPE", None)
        if model_prediction_type is None:
            return None
        return str(getattr(model_prediction_type, "value", model_prediction_type))

    def _training_batch_string(self) -> str:
        batch_size = self.config.train_batch_size
        gradient_accumulation_steps = int(getattr(self.config, "gradient_accumulation_steps", 1) or 1)
        if gradient_accumulation_steps > 1:
            return (
                f"\nLearning rate {self.config.learning_rate}, batch size {batch_size}, "
                f"and {gradient_accumulation_steps} gradient accumulation steps."
            )
        return f"\nLearning rate {self.config.learning_rate} and batch size {batch_size}."

    def _prediction_schedule_string(self) -> str:
        prediction_type = self._resolved_prediction_type()
        if prediction_type in {"epsilon", "v_prediction"}:
            return (
                f"\nTrained with {prediction_type} prediction type and "
                f"rescale_betas_zero_snr={self.config.rescale_betas_zero_snr}"
                f"\nUsing '{self.config.training_scheduler_timestep_spacing}' timestep spacing."
            )
        if prediction_type == "flow_matching":
            return "\nTraining objective: flow matching."
        if prediction_type:
            return f"\nTraining objective: {prediction_type}."
        return ""

    def _distillation_string(self) -> str:
        distillation_method = getattr(self.config, "distillation_method", None)
        if distillation_method is None:
            return ""
        distillation_method = str(getattr(distillation_method, "value", distillation_method))
        if distillation_method.lower() in {"", "none", "null"}:
            return ""

        lines = [f"Distillation method: {distillation_method}."]
        distillation_config = getattr(self.config, "distillation_config", None)
        if distillation_config:
            lines.append(
                "Distillation config: "
                + json.dumps(
                    distillation_config,
                    sort_keys=True,
                    default=str,
                )
            )
        return "\n" + "\n".join(lines)

    def _commit_message(self, global_step: int | None = None, epoch: int | None = None):
        resolved_epoch = (epoch - 1) if epoch is not None else (StateTracker.get_epoch() - 1)
        resolved_step = global_step if global_step is not None else StateTracker.get_global_step()
        family = getattr(self.config, "model_family", None)
        if family in RECORD_FAMILIES:
            return f"Trained {family} for {resolved_epoch} epochs and {resolved_step} steps.{self._training_batch_string()}"
        return (
            f"Trained for {resolved_epoch} epochs and {resolved_step} steps."
            f"\nTrained with datasets {self.collected_data_backend_str}"
            f"{self._training_batch_string()}"
            f"{self._prediction_schedule_string()}"
            f"{self._distillation_string()}"
            f"\nBase model: {self.config.pretrained_model_name_or_path}"
            f"{self._vae_string()}"
        )

    def _load_hub_token(self):
        if not self.config.push_to_hub:
            return None
        environment_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if environment_token:
            return environment_token.strip()
        token_path = os.path.join(
            os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache/huggingface")), "token"
        )
        if os.path.exists(token_path):
            with open(token_path, "r") as f:
                return f.read().strip()
        raise ValueError(
            f"No Hugging Face Hub token found ({token_path}). Please ensure you have logged in with 'huggingface-cli login'."
        )

    def set_validation_prompts(self, validation_prompts):
        self.validation_prompts = validation_prompts.get("validation_prompts", [])
        self.validation_shortnames = validation_prompts.get("validation_shortnames", [])

    def upload_validation_folder(self, webhook_handler=None, override_path=None, repo_subfolder: str | None = None):
        if webhook_handler:
            webhook_handler.send(
                message=f"Uploading {'model' if override_path is None else 'intermediary checkpoint'} validation samples to Hugging Face Hub as `{self.repo_id}`."
            )
            webhook_handler.send_raw(
                structured_data={"status": "uploading_validation_samples"},
                message_type="training.status",
                message_level="info",
                job_id=StateTracker.get_job_id(),
            )
        if not self.config.push_to_hub:
            return
        assets_path = os.path.join(override_path or self.config.output_dir, "assets")
        if not os.path.isdir(assets_path) or not any(Path(assets_path).iterdir()):
            logger.debug("No validation assets found at %s; skipping upload.", assets_path)
            return
        try:
            self._hub_api.upload_folder(
                repo_id=self._repo_id,
                folder_path=assets_path,
                path_in_repo=self._path_in_repo("assets", repo_subfolder),
                commit_message="Validation samples auto-generated by SimpleTuner",
                token=self.hub_token,
            )
        except Exception as e:
            logger.error(f"Error uploading validation samples to Hugging Face Hub: {e}")

    def upload_model(
        self,
        validation_images,
        validation_audios=None,
        webhook_handler=None,
        override_path=None,
        global_step: int = None,
        epoch: int = None,
        repo_subfolder: str | None = None,
    ):
        is_lora = "lora" in self.config.model_type
        repo_folder = override_path or os.path.join(self.config.output_dir, "" if is_lora else "pipeline")
        save_training_config(repo_folder=repo_folder, config=self.config)
        save_model_card(
            model=self.model,
            repo_id=self.repo_id,
            images=validation_images,
            audios=validation_audios,
            base_model=self.config.pretrained_model_name_or_path,
            train_text_encoder=self.config.train_text_encoder,
            prompt=self.config.validation_prompt,
            validation_prompts=self.validation_prompts,
            validation_shortnames=self.validation_shortnames,
            repo_folder=repo_folder,
            global_step=global_step,
            epoch=epoch,
        )
        if not self.config.push_to_hub:
            return
        if webhook_handler:
            webhook_handler.send(
                message=f"Uploading {'model' if override_path is None else 'intermediary checkpoint'} to Hugging Face Hub as `{self.repo_id}`."
            )
            webhook_handler.send_raw(
                structured_data={"status": "uploading_model"},
                message_type="training.status",
                message_level="info",
                job_id=StateTracker.get_job_id(),
            )

        # A full checkpoint folder upload already includes its assets directory.
        if is_lora or override_path is None:
            try:
                self.upload_validation_folder(
                    webhook_handler=webhook_handler,
                    override_path=override_path,
                    repo_subfolder=repo_subfolder,
                )
            except Exception:
                logger.exception("Error uploading validation images to Hugging Face Hub.")

        attempt = 0
        while attempt < 3:
            attempt += 1
            try:
                if not is_lora:
                    self.upload_full_model(
                        override_path=override_path,
                        global_step=global_step,
                        epoch=epoch,
                        repo_subfolder=repo_subfolder,
                    )
                else:
                    self.upload_lora_model(
                        override_path=override_path,
                        global_step=global_step,
                        epoch=epoch,
                        repo_subfolder=repo_subfolder,
                    )
                    if self.config.use_ema:
                        self.upload_ema_model(override_path=override_path, repo_subfolder=repo_subfolder)
                break
            except Exception as e:
                if webhook_handler:
                    webhook_handler.send(
                        message=f"(attempt {attempt}/3) Error uploading model to Hugging Face Hub: {e}. Retrying..."
                    )
                    webhook_handler.send_raw(
                        structured_data={"status": "uploading_model"},
                        message_type="training.status",
                        message_level="info",
                        job_id=StateTracker.get_job_id(),
                    )
        repo_url = self._repo_url(repo_subfolder)
        if webhook_handler:
            webhook_handler.send(message=f"Model is now available [on Hugging Face Hub]({repo_url}).")
            webhook_handler.send_raw(
                structured_data={"status": "model_available"},
                message_type="training.status",
                message_level="info",
                job_id=StateTracker.get_job_id(),
            )
        return repo_url

    def upload_full_model(
        self,
        override_path=None,
        global_step: int = None,
        epoch: int = None,
        repo_subfolder: str | None = None,
    ):
        if not self.config.push_to_hub:
            return
        folder_path = os.path.join(self.config.output_dir, "pipeline")
        try:
            self._hub_api.upload_folder(
                repo_id=self._repo_id,
                folder_path=override_path or folder_path,
                path_in_repo=self._path_in_repo("", repo_subfolder),
                commit_message=self._commit_message(global_step=global_step, epoch=epoch),
                token=self.hub_token,
            )
        except Exception as e:
            logger.error(f"Failed to upload pipeline to hub: {e}")

    def upload_lora_model(
        self,
        override_path=None,
        global_step: int = None,
        epoch: int = None,
        repo_subfolder: str | None = None,
    ):
        if not self.config.push_to_hub:
            return
        checkpoint_root = override_path or self.config.output_dir
        artifacts = (LORA_SAFETENSORS_FILENAME,)
        if getattr(self.config, "model_family", None) in QWEN4_FAMILIES:
            if self.config.lora_type.lower() == "lycoris":
                artifacts = (LORA_SAFETENSORS_FILENAME, "lycoris_config.json")
            else:
                artifacts = ("adapter_model.safetensors", "adapter_config.json")
        for name in artifacts:
            if not os.path.isfile(os.path.join(checkpoint_root, name)):
                raise FileNotFoundError(f"Missing required artifact: {os.path.join(checkpoint_root, name)}")
        sla_path = os.path.join(checkpoint_root, SLA_ATTENTION_FILENAME)
        try:
            for name in artifacts:
                self._hub_api.upload_file(
                    repo_id=self._repo_id,
                    path_in_repo=self._path_in_repo(name, repo_subfolder),
                    path_or_fileobj=os.path.join(checkpoint_root, name),
                    commit_message=self._commit_message(global_step=global_step, epoch=epoch),
                    token=self.hub_token,
                )
            if os.path.exists(sla_path):
                self._hub_api.upload_file(
                    repo_id=self._repo_id,
                    path_in_repo=self._path_in_repo(SLA_ATTENTION_FILENAME, repo_subfolder),
                    path_or_fileobj=sla_path,
                    commit_message="SLA attention state auto-generated by SimpleTuner",
                    token=self.hub_token,
                )
            else:
                logger.debug("SLA attention state not found at %s; skipping upload.", sla_path)
            readme_path = os.path.join(checkpoint_root, "README.md")
            self._hub_api.upload_file(
                repo_id=self._repo_id,
                path_in_repo=self._path_in_repo("README.md", repo_subfolder),
                path_or_fileobj=readme_path,
                commit_message="Model card auto-generated by SimpleTuner",
                token=self.hub_token,
            )
            config_path = os.path.join(checkpoint_root, "simpletuner_config.json")
            if os.path.exists(config_path):
                self._hub_api.upload_file(
                    repo_id=self._repo_id,
                    path_in_repo=self._path_in_repo("simpletuner_config.json", repo_subfolder),
                    path_or_fileobj=config_path,
                    commit_message="Training config auto-generated by SimpleTuner",
                    token=self.hub_token,
                )
        except Exception as e:
            logger.error(f"Failed to upload LoRA artifacts to hub: {e}")
            raise

    def upload_ema_model(self, override_path=None, repo_subfolder: str | None = None):
        if not self.config.push_to_hub or not self.config.use_ema:
            return
        try:
            check_ema_paths = ["transformer_ema", "unet_ema", "controlnet_ema", "ema"]
            # if any of the folder names are present in the checkpoint dir, we will upload them too
            for check_ema_path in check_ema_paths:
                print(f"Checking for EMA path: {check_ema_path}")
                ema_path = os.path.join(override_path or self.config.output_dir, check_ema_path)
                if os.path.exists(ema_path):
                    print(f"Found EMA checkpoint!")
                    self._hub_api.upload_folder(
                        repo_id=self._repo_id,
                        folder_path=ema_path,
                        path_in_repo=self._path_in_repo("ema", repo_subfolder),
                        commit_message="LoRA EMA checkpoint auto-generated by SimpleTuner",
                        token=self.hub_token,
                    )
        except Exception as e:
            logger.error(f"Failed to upload LoRA EMA weights to hub: {e}")

    def find_latest_checkpoint(self):
        checkpoints = list(Path(self.config.output_dir).rglob("checkpoint-*"))
        highest_checkpoint_value = None
        highest_checkpoint = None
        if len(checkpoints) > 0:
            highest_checkpoint_value = 0
            for checkpoint in checkpoints:
                # split by -
                parts = checkpoint.stem.split("-")
                checkpoint_value = int(parts[-1])
                if checkpoint_value > highest_checkpoint_value:
                    highest_checkpoint_value = checkpoint_value
                    highest_checkpoint = checkpoint

        return highest_checkpoint

    @staticmethod
    def _validation_media_shortname(filename: str, checkpoint_step: int) -> str | None:
        stem = Path(filename).stem
        prefix = f"step_{checkpoint_step}_"
        if not stem.startswith(prefix):
            return None

        remainder = stem[len(prefix) :]
        image_or_video_parts = remainder.rsplit("_", 2)
        if len(image_or_video_parts) == 3 and image_or_video_parts[1].isdigit():
            return image_or_video_parts[0]

        audio_parts = remainder.rsplit("_", 1)
        if len(audio_parts) == 2 and audio_parts[1].isdigit():
            return audio_parts[0]

        return None

    def _filter_checkpoint_validation_media(
        self,
        checkpoint_step: int,
        validation_images: dict | None,
        validation_audios: dict | None,
        checkpoint_assets: dict[str, str] | None = None,
    ) -> tuple[dict, dict]:
        filtered_images = {}
        filtered_audios = {}

        image_shortnames = set(validation_images.keys()) if validation_images else set()
        audio_shortnames = set(validation_audios.keys()) if validation_audios else set()
        shortnames = image_shortnames | audio_shortnames
        if not shortnames:
            return filtered_images, filtered_audios

        if checkpoint_assets is None:
            checkpoint_assets = {
                path.name: str(path) for path in checkpoint_validation_files(self.config.output_dir, checkpoint_step)
            }
        for filename, asset in checkpoint_assets.items():
            shortname = self._validation_media_shortname(filename, checkpoint_step)
            if shortname not in shortnames:
                continue

            suffix = Path(filename).suffix.lower()
            if suffix in VALIDATION_AUDIO_SUFFIXES:
                if shortname in audio_shortnames:
                    filtered_audios.setdefault(shortname, []).append(asset)
                continue
            if shortname in image_shortnames:
                filtered_images.setdefault(shortname, []).append(asset)

        return filtered_images, filtered_audios

    def upload_latest_checkpoint(
        self,
        validation_images: dict,
        validation_audios: dict | None = None,
        webhook_handler=None,
        global_step: int = None,
        epoch: int = None,
        checkpoint_path: str = None,
        checkpoint_assets: dict[str, str] | None = None,
    ):
        checkpoint_path = Path(checkpoint_path) if checkpoint_path else self.find_latest_checkpoint()
        if checkpoint_path:
            logging.info(f"Checkpoint path: {checkpoint_path}")
            try:
                # Extract step number from checkpoint path (e.g., "checkpoint-50" -> 50)
                checkpoint_step = None
                checkpoint_name = os.path.basename(str(checkpoint_path))
                if "checkpoint-" in checkpoint_name:
                    try:
                        checkpoint_step = int(checkpoint_name.split("-")[1])
                    except (IndexError, ValueError):
                        logger.warning(f"Could not extract step number from checkpoint path: {checkpoint_path}")

                # Filter validation media to only include samples from this checkpoint step.
                filtered_images = {}
                filtered_audios = {}
                if (validation_images or validation_audios) and checkpoint_step is not None:
                    filtered_images, filtered_audios = self._filter_checkpoint_validation_media(
                        checkpoint_step,
                        validation_images,
                        validation_audios,
                        checkpoint_assets,
                    )

                # Only use media generated at this checkpoint step. Previous-step benchmark samples
                # should not be associated with the checkpoint model card.
                images_to_upload = filtered_images if filtered_images else None
                audios_to_upload = filtered_audios if filtered_audios else None

                remote_path = None
                if getattr(self.config, "push_checkpoints_to_hub", False) and not getattr(
                    self.config, "hub_checkpoint_root_only", False
                ):
                    remote_path = self.upload_model(
                        validation_images=images_to_upload,
                        validation_audios=audios_to_upload,
                        override_path=checkpoint_path,
                        webhook_handler=webhook_handler,
                        global_step=global_step,
                        epoch=epoch,
                        repo_subfolder=checkpoint_path.name,
                    )
                repo_url = self.upload_model(
                    validation_images=images_to_upload,
                    validation_audios=audios_to_upload,
                    override_path=checkpoint_path,
                    webhook_handler=webhook_handler,
                    global_step=global_step,
                    epoch=epoch,
                )
                remote_path = remote_path or repo_url
                return remote_path, str(checkpoint_path), repo_url
            except Exception as e:
                logger.error(f"Failed to upload latest checkpoint: {e}")
                import traceback

                logger.error(traceback.format_exc())
        return None, str(checkpoint_path) if checkpoint_path else None, self._repo_url() if self.config.push_to_hub else None

    def upload_validation_images(self, validation_images, webhook_handler=None, override_path=None):
        logging.info(f"Validation images for upload: {validation_images}")
        if validation_images and len(validation_images) > 0:
            idx = 0
            for shortname, images in validation_images.items() if type(validation_images) is dict else validation_images:
                # print(f"Shortname {shortname} images: {images}")
                if type(images) is not list:
                    images = [images]
                sub_idx = 0
                for image in images:
                    assets_dir = os.path.join(override_path or self.config.output_dir, "assets")
                    os.makedirs(assets_dir, exist_ok=True)
                    image_path, image_extension = save_image_with_validation_format(
                        image,
                        os.path.join(assets_dir, f"image_{idx}_{sub_idx}"),
                        self.config,
                    )
                    if not self.config.push_to_hub:
                        continue
                    attempt = 0
                    while attempt < 3:
                        attempt += 1
                        try:
                            self._hub_api.upload_file(
                                repo_id=self._repo_id,
                                path_in_repo=f"/assets/image_{idx}_{sub_idx}.{image_extension}",
                                path_or_fileobj=image_path,
                                commit_message="Validation image auto-generated by SimpleTuner",
                                token=self.hub_token,
                            )
                        except Exception as e:
                            if webhook_handler:
                                webhook_handler.send(
                                    message=f"(attempt {attempt}/3) Error uploading validation image to Hugging Face Hub: {e}. Retrying..."
                                )
                                webhook_handler.send_raw(
                                    structured_data={"status": "uploading_validation_samples"},
                                    message_type="training.status",
                                    message_level="info",
                                    job_id=StateTracker.get_job_id(),
                                )
                    sub_idx += 1
                    idx += 1
