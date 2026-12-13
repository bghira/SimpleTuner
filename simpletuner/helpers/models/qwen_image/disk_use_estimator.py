from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 16
    tokens = 512

    @property
    def text_width(self):
        return 4096 if (self.flavour or "v2.1") == "v2.1" else 3584

    @property
    def shares_instance_prompts(self):
        return not (self.flavour or "").startswith("edit-")
