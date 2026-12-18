import torch
from transformers import Qwen4MoeForConditionalGeneration

from .model import next_token_loss


class Qwen4TrainingModel(Qwen4MoeForConditionalGeneration):
    musubi_block_container = "model.language_model"
    _musubi_block_swap = None

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def disable_gradient_checkpointing(self):
        self.gradient_checkpointing_disable()

    def forward(self, input_ids, attention_mask, labels, **media):
        if self._musubi_block_swap is not None:
            self._musubi_block_swap.activate(self.model.language_model.layers, input_ids.device, torch.is_grad_enabled())
        hidden = self.model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True, **media
        ).last_hidden_state
        return next_token_loss(hidden, self.lm_head.weight, labels)
