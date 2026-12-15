from simpletuner.helpers.models.disk_use_estimator import AudioDiskUseEstimator


class DiskUseEstimator(AudioDiskUseEstimator):
    """Audio tokens are supplied by the dataset and text is tokenized during collation."""

    def latent_bytes(self, dataset):
        return 0

    def text_bytes(self, dataset):
        return 0
