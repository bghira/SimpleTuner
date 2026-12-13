from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 24
    text_width = 5120
    per_file_dropout = True
    spatial_stride = 16
    temporal_stride = 4

    @property
    def tokens(self):
        return self.token_limit(4096 if self.flavour == "h3_image" else 512)
