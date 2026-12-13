from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 0
    text_width = 4096

    @property
    def tokens(self):
        return self.token_limit(77, 77)
