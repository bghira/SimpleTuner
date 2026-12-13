from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 4
    tokens = 77

    @property
    def text_width(self):
        return 1024 if (self.config.get("model_family") or "").lower() == "sd2x" else 768
