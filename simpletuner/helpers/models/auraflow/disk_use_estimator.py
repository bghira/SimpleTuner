from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 4
    text_width = 2048

    @property
    def tokens(self):
        return self.token_limit(768 if self.flavour == "pony" else 120)
