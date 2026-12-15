import math

from simpletuner.helpers.models.ace_step.constants import V15_AUDIO_SAMPLES_PER_LATENT, V15_SAMPLE_RATE
from simpletuner.helpers.models.disk_use_estimator import AudioDiskUseEstimator


class DiskUseEstimator(AudioDiskUseEstimator):
    def latent_bytes(self, dataset):
        seconds = self.seconds(dataset)
        if seconds is None:
            return None
        if (self.flavour or "").startswith("v15"):
            return math.ceil(seconds * V15_SAMPLE_RATE / V15_AUDIO_SAMPLES_PER_LATENT) * 64 * self.vae_bytes
        return math.ceil(seconds * 44100 / (512 * 8)) * 8 * 16 * self.vae_bytes

    def text_bytes(self, dataset):
        width = 1024 if (self.flavour or "").startswith("v15") else 768
        return int(self.config.get("tokenizer_max_length") or 256) * width * self.weight_bytes
