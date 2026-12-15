from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 16
    text_width = 4096

    @property
    def tokens(self):
        return self.token_limit(1024)

    @property
    def shares_instance_prompts(self):
        return self.flavour not in {"v0.1-edit", "v0.1-edit-fp8"}
