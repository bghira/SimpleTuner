import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from scripts import benchmark_qwen4_convergence as bench


class TestQwen4Convergence(unittest.TestCase):
    def test_curve_weights_partial_intervals_and_requires_two_checks(self):
        curve = [(0, 2.0), (4, 1.96), (8, 1.99), (12, 1.97), (13, 1.98)]
        self.assertIsNone(bench.summarize(curve[:-1])["step_to_one_percent_drop"])
        summary = bench.summarize(curve)
        self.assertEqual(summary["step_to_one_percent_drop"], 12)
        self.assertAlmostEqual(summary["mean_validation_loss"], (4 * (1.98 + 1.975 + 1.98) + 1.975) / 13)

    def test_contiguous_sequences_never_wrap_or_pad(self):
        tokenizer = Mock()
        tokenizer.tokenize_segment.return_value = list(range(11))
        path = Mock(spec=Path)
        path.name = "sample.txt"
        path.read_text.return_value = "sample"
        rows = bench.sequences(tokenizer, path, 2, 4)
        tokenizer.tokenize_segment.assert_called_once_with("sample", allow_special=False)
        self.assertEqual(rows.tolist(), [[0, 1, 2, 3], [4, 5, 6, 7]])
        with self.assertRaisesRegex(ValueError, "need 12"):
            bench.sequences(tokenizer, path, 3, 4)

    def test_precision_and_cleanup_on_failure(self):
        class Gate(nn.Module):
            def forward(self, hidden):
                return hidden.float() * 0.003001

        layer = SimpleNamespace(ple=Gate())
        hidden = torch.ones(1, dtype=torch.bfloat16)
        original = layer.ple(hidden)
        for mode in ("reference", "repeat", "rounded", "bf16"):
            with self.subTest(mode=mode), self.assertRaisesRegex(RuntimeError, "aborted"):
                with bench.residual_precision([layer], mode):
                    value = layer.ple(hidden)
                    self.assertEqual(value.dtype, torch.bfloat16 if mode == "bf16" else torch.float32)
                    expected = original if mode in ("reference", "repeat") else original.bfloat16().float()
                    torch.testing.assert_close(value.float(), expected, atol=0, rtol=0)
                    raise RuntimeError("aborted")
            torch.testing.assert_close(layer.ple(hidden), original, atol=0, rtol=0)
        with bench.residual_precision([layer], "bf16"), self.assertRaisesRegex(RuntimeError, "BF16 residual"):
            layer.ple(hidden.float())

    def test_validation_scores_shifted_tokens_across_chunk_and_row_boundaries(self):
        validation = torch.arange(522).view(2, 261) % 3
        base = Mock()
        base.lm_head.weight = torch.eye(3)
        base.model.side_effect = lambda input_ids, **kw: SimpleNamespace(
            last_hidden_state=torch.nn.functional.one_hot((input_ids + 1) % 3, 3).float()
        )
        # CPU matmul already returns FP32 for these inputs. out_dtype is CUDA-only.
        with patch.object(torch, "mm", side_effect=lambda a, b, out_dtype: (a @ b).to(out_dtype)):
            scores, predictions = bench.evaluate(base, validation)
        self.assertEqual(scores["accuracy"], 1.0)
        self.assertAlmostEqual(scores["loss"], torch.logsumexp(torch.tensor([0.0, -1.0, -1.0]), 0).item(), places=6)
        self.assertTrue(torch.equal(predictions, validation[:, 1:].flatten()))

    def test_matching_starts_repeats_and_unmodified_evaluation(self):
        class Gate(nn.Module):
            def forward(self, hidden):
                return hidden.float() * 0.003001

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.lora_A = nn.Linear(4, 3, bias=False)
                self.lora_B = nn.Linear(3, 1, bias=False)
                self.model = SimpleNamespace(language_model=SimpleNamespace(layers=[SimpleNamespace(ple=Gate())]))

            def get_base_model(self):
                return self

            def forward(self, input_ids, attention_mask, labels):
                h = input_ids.bfloat16()
                update = self.model.language_model.layers[0].ple(h)
                return ((self.lora_B.weight @ self.lora_A.weight) - (h + update).float().sin()).square().mean()

        model = Model()
        rows = torch.arange(1, 13).view(3, 4)
        events = []

        def score(base, validation):
            gate = base.model.language_model.layers[0].ple
            self.assertFalse(gate._forward_hooks)
            return {"loss": base.lora_B.weight.detach().norm().item()}, torch.tensor([1])

        with patch.object(bench, "evaluate", side_effect=score):
            bench.run_seed(model, rows, rows[:1], 11, 2, 0.001, lambda event, **kw: events.append((event, kw)))

        def curve(mode):
            return [(e["step"], e["loss"]) for kind, e in events if kind == "validation" and e["mode"] == mode]

        for mode in bench.MODES:
            self.assertEqual([step for step, _ in curve(mode)], [0, 2, 3])
            self.assertEqual(curve(mode)[0][1], 0)
        self.assertGreater(curve("reference")[-1][1], 0)
        self.assertEqual(curve("reference"), curve("repeat"))
        gradients = {e["mode"]: e for kind, e in events if kind == "gradient"}
        self.assertEqual(gradients["repeat"]["relative_l2"], 0)
        self.assertGreater(gradients["bf16"]["relative_l2"], 0)
