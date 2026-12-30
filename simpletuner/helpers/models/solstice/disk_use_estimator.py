from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator
from simpletuner.helpers.models.solstice.text import PROMPT_MAX_LENGTH


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 0
    text_width = 2304
    pooled_width = 2304

    @property
    def tokens(self):
        return PROMPT_MAX_LENGTH
