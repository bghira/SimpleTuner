from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 16
    temporal_stride = 4
    text_width = 4096
    tokens = 512
