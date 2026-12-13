import math

from simpletuner.helpers.models.disk_use_estimator import AudioDiskUseEstimator


class DiskUseEstimator(AudioDiskUseEstimator):
    per_file_dropout = True
    frame_rate = 25
    max_frames = 9000
    text_label = "Audio conditioning cache"

    def __init__(self, config):
        super().__init__(config)
        self.language_model = config.get("minimax_music_train_component") == "language_model"
        if self.language_model:
            self.latent_label = "RVQ audio code cache"

    def model_subfolder(self, model):
        return "language_model" if self.language_model else "transformer"

    def lora_targets(self, model):
        return model.LM_LORA_TARGET if self.language_model else super().lora_targets(model)

    def latent_bytes(self, dataset):
        seconds = self.seconds(dataset)
        if seconds is None:
            return None
        if self.language_model:
            # Eight int64 codebooks at 25 Hz.
            return min(self.max_frames, math.ceil(seconds * self.frame_rate)) * 8 * 8
        return math.ceil(seconds * 44100 / 512) * 128 * self.weight_bytes

    def text_bytes(self, dataset):
        if self.language_model:
            return 0
        seconds = self.seconds(dataset)
        if seconds is None:
            return None
        # LM and depth states are stored for each frame, up to six minutes.
        frames = min(self.max_frames, math.ceil(seconds * self.frame_rate))
        return frames * 8 * 4096 * self.weight_bytes
