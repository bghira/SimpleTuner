import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling

from simpletuner.helpers.models.json_caption import prepare_text_inputs


class JsonCaptionTests(unittest.TestCase):
    def test_json_reduction_keeps_short_captions_and_removes_low_priority_keys_first(self):
        def tokenizer(text, **kwargs):
            return {"input_ids": [*text, "</s>"]}

        caption = {
            "high_level_description": "A café",
            "style_description": {"medium": "painting", "color_palette": ["gold"]},
            "compositional_deconstruction": {"elements": [{"desc": "a sign", "bbox": [1, 2, 3, 4]}]},
            "inventory": {"items": 1},
            "watermark_certainty": 0.1,
        }
        prompt = json.dumps(caption, indent=2)
        self.assertEqual(prepare_text_inputs(tokenizer, prompt, len(prompt) + 1), prompt)
        for original in (
            "plain",
            "",
            "{malformed",
            '{"other":"literal"}',
            '{"high_level_description":12}',
            '[{"high_level_description":"x"}]',
        ):
            self.assertEqual(prepare_text_inputs(tokenizer, original, 4), original)
        for key in (None, "watermark_certainty", "inventory", "color_palette"):
            if key == "color_palette":
                del caption["style_description"][key]
            elif key:
                del caption[key]
            compact = json.dumps(caption, ensure_ascii=False, separators=(",", ":"))
            self.assertEqual(prepare_text_inputs(tokenizer, prompt, len(compact) + 1), compact)

    def test_long_captions_retain_whole_elements_and_valid_strings(self):
        def tokenizer(text, **kwargs):
            return {"input_ids": [*text, "</s>"]}

        elements = [{"desc": "a sign", "bbox": [1, 2, 3, 4]}, {"desc": "a bench", "bbox": [5, 6, 7, 8]}]
        caption = {"high_level_description": "A street", "compositional_deconstruction": {"elements": elements}}
        reduced = json.loads(prepare_text_inputs(tokenizer, json.dumps(caption), 135))
        self.assertEqual(reduced["compositional_deconstruction"]["elements"], elements[:1])
        description = 'A "blue" 鳥\n' * 100
        prompt = json.dumps({"high_level_description": description})
        result = prepare_text_inputs(tokenizer, prompt, 65)
        self.assertLessEqual(len(result) + 1, 65)
        shortened = json.loads(result)["high_level_description"]
        self.assertTrue(shortened and description.startswith(shortened))
        with self.assertRaisesRegex(ValueError, "budget"):
            prepare_text_inputs(tokenizer, prompt, 3)


class EncoderBudgetTests(unittest.TestCase):
    def setUp(self):
        import string

        from tokenizers import Tokenizer, models, pre_tokenizers, processors
        from transformers import PreTrainedTokenizerFast

        vocab = {char: i for i, char in enumerate(["[PAD]", "[UNK]", "</s>", *string.printable, "鳥"])}
        backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
        backend.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 2)])
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", eos_token="</s>"
        )
        self.tokenizer.chat_template = (
            "{% for m in messages %}[{{m.role}}]"
            "{{m.content if m.content is string else m.content[0].text}}[/{{m.role}}]{% endfor %}"
            "{% if add_generation_prompt %}[assistant]{% endif %}"
        )
        self.long = json.dumps({"high_level_description": "Bird 鳥" * 120, "inventory": "xyz"}, ensure_ascii=False)
        self.short = ' {"high_level_description": "Bird"} '
        self.device = torch.device("cpu")
        self.encoder = Mock(device=self.device, dtype=torch.float32)
        self.encoder.side_effect = lambda input_ids, **kwargs: SimpleNamespace(hidden_states=[input_ids[..., None]] * 31)

    def decode(self, ids):
        return "".join(self.tokenizer.convert_ids_to_tokens(ids.flatten().tolist(), skip_special_tokens=True))

    def check_description(self, caption):
        result = json.loads(caption)
        self.assertEqual(list(result), ["high_level_description"])
        description = result["high_level_description"]
        self.assertTrue(description and ("Bird 鳥" * 500).startswith(description))

    def test_sd3_only_fits_the_t5_branch(self):
        from simpletuner.helpers.models.sd3.model import SD3

        model = SD3.__new__(SD3)
        model.accelerator = SimpleNamespace(device=self.device)
        model.config = SimpleNamespace(t5_padding="zero", tokenizer_max_length=64)
        model.tokenizers = [self.tokenizer] * 3
        model.text_encoders = [Mock(dtype=torch.float32) for _ in range(3)]
        for clip in model.text_encoders[:2]:
            clip.side_effect = lambda ids, **kwargs: BaseModelOutputWithPooling(
                last_hidden_state=ids[:, 0:1], hidden_states=[ids[..., None]] * 2
            )
        t5 = model.text_encoders[-1]
        t5.side_effect = lambda ids: (ids[..., None].expand(-1, -1, 4),)
        prompts = [self.long, self.short, "plain", ""]
        model._encode_prompts(prompts)
        original_ids = self.tokenizer(prompts, padding="max_length", truncation=True, max_length=77, return_tensors="pt")
        for clip in model.text_encoders[:2]:
            self.assertTrue(torch.equal(clip.call_args.args[0], original_ids.input_ids))
        ids = t5.call_args.args[0]
        self.assertEqual(ids.shape, (4, 64))
        self.check_description(self.decode(ids[0]))
        self.assertEqual([self.decode(row) for row in ids[1:]], prompts[1:])
        self.assertEqual(prompts[0], self.long)

    def test_qwen_training_and_sampling_include_chat_suffix(self):
        from simpletuner.helpers.models.z_image.model import ZImage
        from simpletuner.helpers.models.z_image.pipeline import ZImagePipeline

        prompts = [self.long, self.short]
        model = ZImage.__new__(ZImage)
        model.accelerator = SimpleNamespace(device=self.device)
        model.config = SimpleNamespace(tokenizer_max_length=80)
        model.tokenizers = [self.tokenizer]
        model.text_encoders = [self.encoder]
        trained = model._encode_prompts(prompts, is_negative_prompt=True)
        pipe = SimpleNamespace(tokenizer=self.tokenizer, text_encoder=self.encoder)
        sampled = ZImagePipeline._encode_prompt(pipe, prompts, device=self.device, max_sequence_length=80)
        for i, row in enumerate(sampled):
            self.assertTrue(torch.equal(row, trained["prompt_embeds"][i, trained["attention_mask"][i]]))
            text = self.decode(row)
            self.assertTrue(text.startswith("[user]") and text.endswith("[/user][assistant]"))
            caption = text.removeprefix("[user]").removesuffix("[/user][assistant]")
            if i == 0:
                self.check_description(caption)
            else:
                self.assertEqual(caption, self.short)
        self.assertEqual(prompts, [self.long, self.short])

    def test_flux2_mistral_counts_system_and_user_messages(self):
        from simpletuner.helpers.models.flux2.model import SYSTEM_MESSAGE, Flux2
        from simpletuner.helpers.models.flux2.pipeline import Flux2Pipeline

        model = Flux2.__new__(Flux2)
        model.accelerator = SimpleNamespace(device=self.device)
        model._mistral_processor = self.tokenizer
        model._mistral_model = self.encoder
        model._get_text_encoder_layers = lambda: (10, 20, 30)
        prompts = [self.long, "a[IMG]b"]
        training, _ = model._encode_prompts_mistral(prompts)
        sampled = Flux2Pipeline._get_mistral_3_small_prompt_embeds(self.encoder, self.tokenizer, prompts)
        self.assertTrue(torch.equal(training, sampled))
        prefix = f"[system]{SYSTEM_MESSAGE}[/system][user]"
        self.check_description(self.decode(training[0, :, 0]).removeprefix(prefix).removesuffix("[/user]"))
        self.assertEqual(self.decode(training[1, :, 0]), prefix + "ab[/user]")

    def test_sana_gemma_preserves_case_and_json_in_both_pipelines(self):
        from simpletuner.helpers.models.common import PipelineTypes
        from simpletuner.helpers.models.sana.model import Sana

        for kind in (PipelineTypes.TEXT2IMG, PipelineTypes.IMG2IMG):
            with self.subTest(kind=kind):
                cls = Sana.PIPELINE_CLASSES[kind]
                pipe = cls.__new__(cls)
                pipe.tokenizer = self.tokenizer
                pipe.transformer = None
                pipe.text_encoder = Mock(dtype=torch.float32, side_effect=lambda ids, **kwargs: (ids[..., None],))
                states, mask, _, _ = pipe.encode_prompt(
                    [self.long, self.short, "Cat"],
                    device=self.device,
                    do_classifier_free_guidance=False,
                    max_sequence_length=64,
                    clean_caption=False,
                    complex_human_instruction=None,
                )
                texts = [self.decode(row[valid.bool()]) for row, valid in zip(states, mask, strict=True)]
                self.check_description(texts[0])
                self.assertEqual(texts[1:], [self.short, "cat"])

    def test_wan_fits_umt5_without_cleaning_json(self):
        from simpletuner.helpers.models.common import PipelineTypes
        from simpletuner.helpers.models.wan.model import Wan

        class Encoder(torch.nn.Module):
            def forward(self, ids, mask):
                return SimpleNamespace(last_hidden_state=ids[..., None])

        for kind in (PipelineTypes.TEXT2IMG, PipelineTypes.IMG2VIDEO):
            with self.subTest(kind=kind):
                cls = Wan.PIPELINE_CLASSES[kind]
                pipe = cls.__new__(cls)
                pipe.tokenizer = self.tokenizer
                pipe.text_encoder = Encoder()
                pipe.text_encoder.register_buffer("device_marker", torch.zeros(1))
                states = pipe._get_t5_prompt_embeds(
                    [self.long, self.short], device=self.device, max_sequence_length=64, dtype=torch.long
                )
                self.check_description(self.decode(states[0]))
                self.assertEqual(self.decode(states[1]), self.short)

    def test_gemma_counts_instruction_motion_suffix_and_special_tokens(self):
        from simpletuner.helpers.models.sanavideo.pipeline import SanaVideoPipeline

        pipe = SanaVideoPipeline.__new__(SanaVideoPipeline)
        pipe.tokenizer = self.tokenizer
        pipe.text_encoder = lambda ids, **kwargs: (ids[..., None],)
        states, mask = pipe._get_gemma_prompt_embeds(
            [self.long, self.short, "Cat"],
            self.device,
            torch.long,
            max_sequence_length=80,
            complex_human_instruction=["Instruction"],
            motion_score=30.0,
        )
        texts = [self.decode(row[valid.bool()]) for row, valid in zip(states, mask, strict=True)]
        suffix = " motion score: 30.0."
        self.assertTrue(texts[0].startswith("Instruction") and texts[0].endswith(suffix))
        self.check_description(texts[0].removeprefix("Instruction").removesuffix(suffix))
        self.assertEqual(texts[1:], ["Instruction" + text + suffix for text in (self.short, "cat")])

    def test_qwen_image_fits_post_encoder_slice(self):
        from simpletuner.helpers.models.qwen_image.pipeline import QwenImagePipeline

        pipe = QwenImagePipeline.__new__(QwenImagePipeline)
        pipe.tokenizer = self.tokenizer
        pipe.text_encoder = self.encoder
        pipe.tokenizer_max_length = 128
        pipe.prompt_template_encode = "system{}[/user]"
        pipe.prompt_template_encode_start_idx = len("system")
        states, mask = pipe.encode_prompt([self.long, self.short], device=self.device, max_sequence_length=64)
        text = self.decode(states[0])
        self.assertTrue(text.endswith("[/user]"))
        self.check_description(text.removesuffix("[/user]"))
        self.assertEqual(self.decode(states[1]), self.short + "[/user]")

    def test_qwen_edit_counts_template_and_expanded_image_tokens(self):
        from simpletuner.helpers.models.qwen_image.pipeline import QwenImageEditPipeline
        from simpletuner.helpers.models.qwen_image.pipeline_edit_plus import QwenImageEditPlusPipeline

        def process(text, images, **kwargs):
            self.assertEqual(text[0].count("<|image_pad|>"), 1)
            expanded = text[0].replace("<|image_pad|>", "v" * 40)
            batch = self.tokenizer([expanded], **kwargs)
            batch["pixel_values"] = batch["image_grid_thw"] = None
            return batch

        for cls in (QwenImageEditPipeline, QwenImageEditPlusPipeline):
            with self.subTest(cls=cls):
                pipe = cls(None, None, None, self.tokenizer, None, None)
                pipe.processor = Mock(tokenizer=self.tokenizer, side_effect=process)
                pipe.text_encoder = self.encoder
                pipe.tokenizer_max_length = 512
                pipe.encode_prompt([self.long], image=[object()], device=self.device)
                self.assertEqual(pipe.processor.call_count, 2)
                text = self.decode(self.encoder.call_args.kwargs["input_ids"])
                self.assertTrue(text.endswith("<|im_end|>\n<|im_start|>assistant\n"))
                self.check_description(text[text.index("{") : text.rindex("}") + 1])

    def test_kandinsky_qwen_template_does_not_change_clip_input(self):
        from simpletuner.helpers.models.kandinsky6_video.model import Kandinsky6Pipeline

        def tokenize(text, images, videos, **kwargs):
            return self.tokenizer(text, **kwargs)

        processor = Mock(tokenizer=self.tokenizer, side_effect=tokenize)
        qwen = Mock(side_effect=lambda input_ids, **kw: {"hidden_states": [input_ids[..., None]]})
        clip = Mock(return_value={"pooler_output": torch.zeros(2, 1)})
        prompts = [json.dumps({"high_level_description": "Bird 鳥" * 500}, ensure_ascii=False), "plain"]
        Kandinsky6Pipeline._get_prompt_embeds(prompts, processor, qwen, self.tokenizer, clip, 1024, self.device)
        encoded = self.decode(qwen.call_args.kwargs["input_ids"][0])
        self.assertEqual(encoded, processor.call_args.kwargs["text"][0])
        self.check_description(encoded[encoded.index("{") : encoded.rindex("}") + 1])
        original = self.tokenizer(prompts, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        self.assertTrue(torch.equal(clip.call_args.kwargs["input_ids"], original.input_ids))

    def test_diffusers_inputs_keep_templates_and_skip_destructive_cleaning(self):
        from simpletuner.helpers.models.deepfloyd.model import IFPipeline, IFSuperResolutionPipeline
        from simpletuner.helpers.models.ltxvideo.model import LTXPipeline
        from simpletuner.helpers.models.lumina2.model import Lumina2Pipeline

        for cls in (IFPipeline, IFSuperResolutionPipeline):
            with self.subTest(cls=cls):
                pipe = cls.__new__(cls)
                pipe.tokenizer = self.tokenizer
                reduced, short = pipe._text_preprocessing([self.long, self.short], clean_caption=True)
                self.check_description(reduced)
                self.assertLessEqual(len(self.tokenizer(reduced).input_ids), 77)
                self.assertEqual(short, self.short)

        ltx = LTXPipeline.__new__(LTXPipeline)
        ltx.tokenizer = self.tokenizer
        ltx.text_encoder = Mock(dtype=torch.float32, side_effect=lambda ids: (ids[..., None],))
        states, _ = ltx._get_t5_prompt_embeds(self.long, device=self.device, max_sequence_length=64)
        self.check_description(self.decode(states))

        lumina = Lumina2Pipeline.__new__(Lumina2Pipeline)
        lumina.tokenizer = self.tokenizer
        lumina.text_encoder = self.encoder
        prefix = "System <Prompt Start> "
        states, _ = lumina._get_gemma_prompt_embeds(prefix + self.long, device=self.device, max_sequence_length=80)
        self.check_description(self.decode(states).removeprefix(prefix))

    def test_ideogram_keeps_the_overflow_error_for_plain_prompts(self):
        from simpletuner.helpers.models.ideogram.pipeline import _tokenize_prompt

        config = SimpleNamespace(is_v46=False, max_text_tokens=64)
        with self.assertRaisesRegex(ValueError, "max_text_tokens"):
            _tokenize_prompt(self.tokenizer, config, "x" * 65)
        ids, length = _tokenize_prompt(self.tokenizer, config, self.long)
        self.assertLessEqual(length, config.max_text_tokens)
        self.check_description(self.decode(ids).removeprefix("[user]").removesuffix("[/user][assistant]"))
