from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 48
    spatial_stride = 16
    temporal_stride = 4
    per_file_dropout = True
    text_label = "Reasoner cache"

    @property
    def tokens(self):
        return self.token_limit(4096)

    @property
    def text_width(self):
        # Each layer stores keys and values. Edge also stores generation keys.
        if self.flavour == "edge":
            return 28 * 3 * 8 * 128
        layers = 64 if (self.flavour or "").startswith("super") else 36
        return layers * 2 * 8 * 128
