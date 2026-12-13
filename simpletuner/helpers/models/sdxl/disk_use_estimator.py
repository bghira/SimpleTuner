from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 4
    text_width = 2048
    pooled_width = 1280
    tokens = 77
