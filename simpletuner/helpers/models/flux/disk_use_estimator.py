from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 16
    text_width = 4096
    pooled_width = 768

    @property
    def tokens(self):
        return 256 if self.flavour == "schnell" else 512
