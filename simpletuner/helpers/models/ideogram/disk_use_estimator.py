from simpletuner.helpers.configuration.cli_utils import _is_truthy
from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator
from simpletuner.helpers.models.ideogram.constants import DEFAULT_IDEOGRAM_FLAVOUR, QWEN3_VL_ACTIVATION_LAYERS


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 32
    tokens = 2048

    @property
    def per_file_dropout(self):
        return str(self.flavour or DEFAULT_IDEOGRAM_FLAVOUR).startswith("4.6")

    @property
    def text_width(self):
        full = 4096 * len(QWEN3_VL_ACTIVATION_LAYERS)
        if self.per_file_dropout:
            return full
        if any(_is_truthy(self.config.get(key)) for key in ("text_embed_full_cache", "train_text_encoder")):
            return full
        if self.config.get("model_type") == "lora":
            targets = str(self.config.get("peft_lora_target_modules") or "")
            if self.config.get("lora_type", "standard") != "standard" or "llm_cond_" in targets:
                return full
        return 4608
