from transformers import Qwen4MoeForConditionalGeneration

from .model import next_token_loss


class Qwen4TrainingModel(Qwen4MoeForConditionalGeneration):
    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def disable_gradient_checkpointing(self):
        self.gradient_checkpointing_disable()

    def forward(self, input_ids, attention_mask, labels, **media):
        hidden = self.model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True, **media
        ).last_hidden_state
        return next_token_loss(hidden, self.lm_head.weight, labels)
