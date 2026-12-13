from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 16
    temporal_stride = 4
    text_width = 4096
    tokens = 512

    def __init__(self, config):
        super().__init__(config)
        if self.flavour == "ti2v-5b-2.2":
            self.channels = 48
            self.spatial_stride = 16
