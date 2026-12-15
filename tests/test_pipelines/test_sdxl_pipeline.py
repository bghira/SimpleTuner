from unittest.mock import patch

import torch
from diffusers import AutoencoderKL, EulerDiscreteScheduler, UNet2DConditionModel

from tests.test_pipelines._common import PipelineTestCase, RescaleNoiseCfgMixin, RetrieveLatentsMixin, RetrieveTimestepsMixin


class TestSDXLPipeline(
    RetrieveTimestepsMixin,
    RetrieveLatentsMixin,
    RescaleNoiseCfgMixin,
    PipelineTestCase,
):
    module_name = "sdxl"

    def test_decode_restores_active_attention(self):
        pipeline = self.pipeline_module.StableDiffusionXLPipeline(
            vae=AutoencoderKL(block_out_channels=(8,), norm_num_groups=4),
            unet=UNet2DConditionModel(
                sample_size=8,
                block_out_channels=(8,),
                norm_num_groups=4,
                down_block_types=("CrossAttnDownBlock2D",),
                up_block_types=("CrossAttnUpBlock2D",),
                layers_per_block=1,
                cross_attention_dim=8,
                attention_head_dim=2,
                addition_embed_type="text_time",
                addition_time_embed_dim=2,
                projection_class_embeddings_input_dim=20,
            ),
            scheduler=EulerDiscreteScheduler(),
            text_encoder=None,
            text_encoder_2=None,
            tokenizer=None,
            tokenizer_2=None,
            add_watermarker=False,
        )
        functional = torch.nn.functional
        native = functional.scaled_dot_product_attention

        def check_decoder_attention(module, inputs):
            self.assertIs(functional.scaled_dot_product_attention, native)

        with (
            pipeline.vae.decoder.register_forward_pre_hook(check_decoder_attention),
            patch.object(functional, "scaled_dot_product_attention_sdpa", native, create=True),
            patch.object(functional, "scaled_dot_product_attention", wraps=native) as active,
        ):
            result = pipeline(
                prompt_embeds=torch.zeros(1, 3, 8),
                pooled_prompt_embeds=torch.zeros(1, 8),
                num_inference_steps=1,
                output_type="pt",
            )
            self.assertEqual(result.images.shape, (1, 3, 8, 8))
            self.assertIs(functional.scaled_dot_product_attention, active)
