import torch
from transformers import Qwen4MoeForConditionalGeneration

from .checkpointing import Qwen4Checkpointing
from .context_parallel import install_context_parallel, install_linear_attention
from .experts import install_expert_kernels
from .indexed_attention import install_tiled_attention
from .kernels import install_hyper_connection_kernels, install_ple_kernels, metal_enabled
from .model import next_token_loss


class Qwen4TrainingModel(Qwen4Checkpointing, Qwen4MoeForConditionalGeneration):
    musubi_block_container = "model.language_model"

    def __init__(self, config):
        super().__init__(config)
        self._context_parallel = None
        decoder = self.model.language_model
        install_tiled_attention(decoder.layers)
        install_linear_attention(decoder.layers)
        install_ple_kernels(decoder.layers)
        install_hyper_connection_kernels(decoder.layers)
        install_expert_kernels(decoder.layers)
        if metal_enabled():
            from .metal_norm import install_grouped_norms

            install_grouped_norms(decoder)

    def enable_context_parallel(self, group):
        self._context_parallel = install_context_parallel(self.model.language_model, group)

    def forward(self, input_ids, attention_mask=None, labels=None, evaluator=None, hidden_states_only=False, **media):
        if self._musubi_block_swap is not None:
            self._musubi_block_swap.activate(self.model.language_model.layers, input_ids.device, torch.is_grad_enabled())
        if labels is None and not hidden_states_only:
            return super().forward(input_ids=input_ids, attention_mask=attention_mask, **media)
        # Held-out evaluation and generation run on rank zero only.
        cp = self._context_parallel if self.training else None
        length = input_ids.shape[1]
        if cp is not None:
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            if padding := -input_ids.shape[1] % cp.size:
                input_ids = torch.nn.functional.pad(input_ids, (0, padding))
                attention_mask = torch.nn.functional.pad(attention_mask, (0, padding))
                if "mm_token_type_ids" in media:
                    media["mm_token_type_ids"] = torch.nn.functional.pad(media["mm_token_type_ids"], (0, padding))
            media["qwen4_cp"] = cp
        hidden = self.model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True, **media
        ).last_hidden_state
        if hidden_states_only:
            return cp.gather_hidden(hidden, length) if cp is not None else hidden
        if cp is not None:
            return cp.loss(hidden, self.lm_head.weight, labels)
        return next_token_loss(hidden, self.lm_head.weight, labels, evaluator)
