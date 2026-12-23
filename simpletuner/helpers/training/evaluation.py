import logging
import os

import torch

from simpletuner.helpers.training.state_tracker import StateTracker

logger = logging.getLogger("ModelEvaluator")
from simpletuner.helpers.training.multi_process import should_log

if should_log():
    logger.setLevel(os.environ.get("SIMPLETUNER_LOG_LEVEL", "INFO"))
else:
    logger.setLevel("ERROR")

model_evaluator_map = {
    "clip": "CLIPModelEvaluator",
    "text": "TextModelEvaluator",
}


class ModelEvaluator:
    def __init__(self, pretrained_model_name_or_path):
        raise NotImplementedError("Subclasses is incomplete, no __init__ method was found.")

    def evaluate(self, images, prompts):
        raise NotImplementedError("Subclasses should implement the evaluate() method.")

    @staticmethod
    def from_config(args):
        """Instantiate a ModelEvaluator from the training config, if set to do so."""
        accelerator = StateTracker.get_accelerator()
        if accelerator is None or not getattr(accelerator, "is_main_process", True):
            return None
        evaluation_type = getattr(args, "evaluation_type", None)
        if evaluation_type is not None and evaluation_type.lower() != "" and evaluation_type.lower() != "none":
            model_evaluator = model_evaluator_map[evaluation_type]
            pretrained_model_path = getattr(args, "pretrained_evaluation_model_name_or_path", None)
            return globals()[model_evaluator](pretrained_model_path)

        return None


class TextModelEvaluator(ModelEvaluator):
    """Score supervised next tokens without materializing sequence × vocabulary logits."""

    def __init__(self, pretrained_model_name_or_path=None):
        # Text evaluation uses the active model's language head.
        self.pretrained_model_name_or_path = pretrained_model_name_or_path

    @torch.no_grad()
    def evaluate(self, states, weight, targets):
        loss_sum = states.new_zeros((), dtype=torch.float32)
        correct = states.new_zeros((), dtype=torch.long)
        for start in range(0, targets.numel(), 128):
            chunk = states[start : start + 128]
            labels = targets[start : start + 128]
            logits = torch.nn.functional.linear(chunk, weight).float()
            loss_sum += torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
            correct += logits.argmax(dim=-1).eq(labels).sum()
        return loss_sum, correct


class _CLIPFeatureTensors(torch.nn.Module):
    """Expose Transformers 5's projected features to TorchMetrics as tensors."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.config = model.config

    def get_image_features(self, pixel_values):
        return self.model.get_image_features(pixel_values=pixel_values, return_dict=True).pooler_output

    def get_text_features(self, input_ids, attention_mask):
        features = self.model.get_text_features(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        return features.pooler_output


class CLIPModelEvaluator(ModelEvaluator):
    def __init__(self, pretrained_model_name_or_path="openai/clip-vit-large-patch14-336"):
        self.pretrained_model_name_or_path = pretrained_model_name_or_path

    def evaluate(self, images, prompts):
        from torchmetrics.multimodal.clip_score import CLIPScore
        from torchvision.transforms.functional import to_tensor
        from transformers import CLIPModel

        metric = CLIPScore(model_name_or_path=self.pretrained_model_name_or_path, sync_on_compute=False)
        if isinstance(metric.model, CLIPModel):
            metric.model = _CLIPFeatureTensors(metric.model)
        images_tensor = torch.stack([to_tensor(image) * 255 for image in images])
        metric.update(images_tensor, prompts)
        return metric.compute().detach().cpu()
