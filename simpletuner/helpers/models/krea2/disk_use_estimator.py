from simpletuner.helpers.configuration.cli_utils import _is_truthy
from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 16
    text_width = 2560
    tokens = 512

    @property
    def shares_instance_prompts(self):
        return not _is_truthy(self.config.get("krea2_reference_latents"))
