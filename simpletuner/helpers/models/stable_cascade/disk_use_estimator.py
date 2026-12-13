from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 16
    spatial_stride = 32
    text_width = 1280
    pooled_width = 1280
    tokens = 77
