from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 16
    temporal_stride = 4
    text_width = 3584
    pooled_width = 768

    @property
    def tokens(self):
        return self.token_limit(256, 256)
