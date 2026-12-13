from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 128
    spatial_stride = 16
    text_width = 3072

    @property
    def tokens(self):
        return self.token_limit(2048)
