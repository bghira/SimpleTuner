from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 16
    text_width = 3584
    tokens = 512

    @property
    def shares_instance_prompts(self):
        return self.flavour != "edit"
