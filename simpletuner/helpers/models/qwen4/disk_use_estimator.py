from simpletuner.helpers.models.disk_use_estimator import DiskUseEstimator as BaseEstimator


class DiskUseEstimator(BaseEstimator):

    temporal_stride = None

    def latent_bytes(self, dataset):
        return 0

    def text_bytes(self, dataset):
        return 0

    def model_subfolder(self, model):
        return "."
