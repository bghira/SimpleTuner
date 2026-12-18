from simpletuner.helpers.models.disk_use_estimator import DiskUseEstimator as BaseEstimator
from simpletuner.helpers.models.qwen4.lokr import GROUPS


class DiskUseEstimator(BaseEstimator):

    temporal_stride = None
    lokr_groups = GROUPS

    def latent_bytes(self, dataset):
        return 0

    def text_bytes(self, dataset):
        return 0

    def model_subfolder(self, model):
        return "."
