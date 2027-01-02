"""H100 image attention dispatch, dynamic cache boundaries and gradients."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from simpletuner.helpers.training.kohaku_fa_cute import h100_image, scaled_dot_product_attention


class ImagePolicyTests(unittest.TestCase):
    def setUp(self):
        self.props = SimpleNamespace(
            name="NVIDIA H100 80GB HBM3", major=9, minor=0, multi_processor_count=132, total_memory=85_000_000_000
        )
        self.enterContext(patch.object(torch.cuda, "get_device_properties", return_value=self.props))

    def selected(self, mode="backward", *, batch=32, heads=24, kv_heads=24, dim=64, dtype=torch.bfloat16, **changes):
        layouts = [(dtype, (batch, heads, -1, dim), (-8, -8, -8, 1), 16)] * 14
        layouts[1] = layouts[2] = (dtype, (batch, kv_heads, -1, dim), (-8, -8, -8, 1), 16)
        arguments = dict(
            device=0,
            mode=mode,
            causal=False,
            masked=False,
            layouts=layouts,
            configuration=(64, 64, 4, True, mode == "backward", True, True),
            kv_configuration=(64, 64, 4, True, True, True, True),
            vector=8,
            base_vector=8,
        )
        return h100_image.eligible(**(arguments | changes))

    def test_only_qualified_image_schedules(self):
        for mode in ("forward", "backward"):
            for batch in (1, 4, 8, 16, 32):
                self.assertTrue(self.selected(mode, batch=batch))
            for changes in (
                dict(masked=True),
                dict(causal=True),
                dict(kv_heads=8),
                dict(heads=6, kv_heads=6),
                *(dict(dim=dim) for dim in (16, 128, 256, 512)),
                dict(dtype=torch.float16),
                dict(vector=1),
                dict(base_vector=4),
                dict(batch=2),
                dict(batch=64),
                dict(configuration=(64, 64, 4, True, mode == "backward", False, False)),
                dict(kv_configuration=(32, 64, 4, True, True, True, True)),
            ):
                with self.subTest(mode=mode, changes=changes):
                    self.assertFalse(self.selected(mode, **changes))

    def test_other_hopper_devices_and_partitions_keep_the_original_schedule(self):
        for name, count in (("NVIDIA H100 PCIe", 114), ("NVIDIA H200", 132), ("NVIDIA H100 80GB HBM3", 66)):
            self.props.name, self.props.multi_processor_count = name, count
            self.assertFalse(self.selected())

        self.props.name = "NVIDIA H100 80GB HBM3"
        self.props.multi_processor_count = 132
        self.props.total_memory = 68_000_000_000
        self.assertFalse(self.selected())

    def test_specialization_does_not_modify_fallback(self):
        def owner():
            return SimpleNamespace(full_visibility=False, full_copies=False, stage_statistics=False, image_tail=False)

        generic = SimpleNamespace(query=owner(), keyvalue=owner())
        tuned = h100_image.complete_tiles(generic, "backward")
        self.assertTrue(tuned.query.full_visibility and tuned.keyvalue.full_copies)
        self.assertTrue(tuned.keyvalue.stage_statistics)
        self.assertFalse(tuned.query.stage_statistics)
        partial = h100_image.partial_tiles(generic, "backward")
        for candidate in (partial.query, partial.keyvalue, h100_image.partial_tiles(owner(), "forward")):
            self.assertTrue(candidate.image_tail)
            self.assertFalse(candidate.full_copies or candidate.full_visibility)
        self.assertTrue(partial.keyvalue.stage_statistics)
        self.assertFalse(partial.query.stage_statistics)
        self.assertFalse(generic.query.image_tail or generic.keyvalue.image_tail or tuned.query.image_tail)
        self.assertFalse(generic.keyvalue.stage_statistics or generic.query.full_visibility or generic.keyvalue.full_copies)


def _full_h100():
    return torch.cuda.is_available() and h100_image.is_full_h100(
        torch.cuda.get_device_properties(torch.cuda.current_device())
    )


@unittest.skipUnless(_full_h100(), "Requires a full H100 SXM")
class ImageAttentionTests(unittest.TestCase):
    def setUp(self):
        from simpletuner.helpers.training.kohaku_fa_cute import kernels, native

        self.kernels = kernels
        self.extension = native.extension()
        self.reset()
        self.addCleanup(self.reset)
        torch.manual_seed(7351)

    def reset(self):
        self.extension.clear_cache()
        self.kernels._compile_kernel.cache_clear()

    def inputs(self, queries, keys):
        def tensor(n):
            return torch.randn(1, n, 24, 64, dtype=torch.bfloat16, device="cuda").transpose(1, 2)

        return tensor(queries).contiguous(), tensor(keys).contiguous(), tensor(keys), tensor(queries).contiguous()

    def run_attention(self, operands, scale, call=scaled_dot_product_attention):
        q, k, v, dout = operands
        inputs = [x.detach().requires_grad_() for x in (q, k, v)]
        out = call(*inputs, scale=scale)
        return (out.detach(), *torch.autograd.grad(out, inputs, dout))

    def test_full_and_partial_tiles_reuse_native_programs_in_both_directions(self):
        # The native cache separates lengths below 1024. Each class must
        # handle complete tiles, partial tiles and other shapes in any order.
        cases = [
            ((4096, 4096), 0.125),
            ((4095, 4096), -0.125),
            ((4096, 4097), 0.25),
            ((4096, 4096), -0.125),
            ((4096, 4096), 0.0),
            ((4104, 4104), 0.125),
            ((4095, 4095), -0.125),
            ((193, 193), 0.0),
            ((191, 191), 0.125),
            ((192, 192), 0.125),
            ((1024, 1024), 0.125),
            ((4224, 4224), 0.125),
            ((4225, 4225), 0.125),
        ]
        tensors = [(self.inputs(*shape), scale) for shape, scale in cases]
        with patch.object(h100_image, "eligible", return_value=False):
            control = [self.run_attention(*case) for case in tensors]
        for indices in (range(len(tensors)), reversed(range(len(tensors)))):
            self.reset()
            with patch.object(h100_image, "complete_tiles", wraps=h100_image.complete_tiles) as select:
                for i in indices:
                    actual = self.run_attention(*tensors[i])
                    for got, expected in zip(actual, control[i]):
                        torch.testing.assert_close(got, expected, atol=0, rtol=0)
                self.assertCountEqual([call.args[1] for call in select.call_args_list], ["forward", "backward"])
                self.assertEqual(self.extension.cache_size(), 4)
