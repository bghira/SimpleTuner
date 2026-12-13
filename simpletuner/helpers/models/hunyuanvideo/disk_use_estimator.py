from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 32
    spatial_stride = 16
    temporal_stride = 4
    text_width = 3584
    tokens = 1000
