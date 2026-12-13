from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 16
    text_width = 2304

    @property
    def tokens(self):
        return self.token_limit(256, 512)
