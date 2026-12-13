from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 16
    text_width = (32 + 1) * 4096  # Llama layers and T5
    pooled_width = 2048

    @property
    def tokens(self):
        return self.token_limit(128, 128)
