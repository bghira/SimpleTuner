from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 128
    spatial_stride = 16
    text_width = 4096

    @property
    def tokens(self):
        return self.token_limit(4096, 4096)

    @property
    def per_file_dropout(self):
        return self.flavour in {"base-edit", "sft-edit"}
