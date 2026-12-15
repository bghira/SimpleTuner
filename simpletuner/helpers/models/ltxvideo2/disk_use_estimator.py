from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 128
    spatial_stride = 32
    temporal_stride = 8
    text_width = 49 * 3840  # Stacked Gemma hidden states
    tokens = 1024
