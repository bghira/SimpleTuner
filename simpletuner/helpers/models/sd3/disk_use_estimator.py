from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 16
    text_width = 4096
    pooled_width = 2048

    @property
    def tokens(self):
        return 77 + self.token_limit(154, 154)
