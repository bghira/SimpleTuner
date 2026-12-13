from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 128
    spatial_stride = 16
    tokens = 512

    @property
    def text_width(self):
        # Three hidden layers of Qwen3 (Klein) or Mistral (Dev).
        return 3 * {"klein-4b": 2560, "klein-9b": 4096}.get(self.flavour or "klein-9b", 5120)
