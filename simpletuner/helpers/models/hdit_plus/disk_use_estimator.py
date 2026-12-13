from simpletuner.helpers.models.disk_use_estimator import SpatialDiskUseEstimator


class DiskUseEstimator(SpatialDiskUseEstimator):
    channels = 0

    def text_bytes(self, dataset):
        # SigLIP and UMT5 streams.
        return (256 * 1152 + 512 * 768) * self.weight_bytes
