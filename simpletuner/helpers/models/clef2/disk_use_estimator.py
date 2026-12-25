from simpletuner.helpers.models.qwen4.disk_use_estimator import DiskUseEstimator as Qwen4DiskUseEstimator


class DiskUseEstimator(Qwen4DiskUseEstimator):
    """Clef-2 stores the backbone and the separate joint head at the repository root."""

    def trainable_parameters(self, model, tensors):
        if self.config.get("model_type") == "lora":
            selected = ((name, shape) for name, shape in tensors if name.startswith("model.language_model."))
        else:
            selected = ((name, shape) for name, shape in tensors if not name.startswith(("model.", "lm_head.", "mtp.")))
        return super().trainable_parameters(model, selected)

    def outputs(self, model, parameters, notes):
        if self.config.get("model_type") == "lora":
            return super().outputs(model, parameters, notes)
        result = super().outputs(None, parameters, notes)
        result.update(mode="Decision head", model_bytes=model)
        return result
