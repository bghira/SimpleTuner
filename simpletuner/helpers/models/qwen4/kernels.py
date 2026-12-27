"""Select local Qwen4 kernels for the active device and attention backend."""

from functools import cache, partial

import torch
from torch import nn
from torch.nn import functional as F
from transformers.utils import is_triton_available


@cache
def metal_family():
    """Return the supported Apple GPU family ('m3' or 'm5'), or None."""
    if not (torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader")):
        return None
    name = torch.backends.mps.get_name()
    if name.startswith("Apple M5"):
        return "m5"
    if name.startswith("Apple M3"):
        return "m3"
    return None


def metal_enabled():
    return metal_family() is not None


def metal_is_m5():
    return metal_family() == "m5"


def use_metal(x):
    return x.is_mps and not torch.compiler.is_compiling() and metal_enabled()


def metal_contiguous(x, alignment=4):
    """Pack for vector loads, including contiguous slices with an unaligned element offset."""
    if x.storage_offset() % alignment:
        return x.clone(memory_format=torch.contiguous_format)
    return x.contiguous()


def kohaku_enabled():
    from simpletuner.helpers.training import kohaku_fa_cute as cute

    sdpa = torch.nn.functional.scaled_dot_product_attention
    return sdpa is cute.scaled_dot_product_attention or sdpa is cute.automatic_scaled_dot_product_attention


@torch.compiler.assume_constant_result
def _supported_device(device):
    return torch.version.hip is None and torch.cuda.get_device_capability(device) in ((8, 9), (9, 0))


def supports_layer_kernels(weight):
    return weight.is_cuda and weight.dtype == torch.bfloat16 and kohaku_enabled() and _supported_device(weight.device)


def layer_kernels(x, weight):
    if (
        weight.device == x.device
        and x.dtype in (torch.bfloat16, torch.float32)
        and x.numel()
        and supports_layer_kernels(weight)
    ):
        from simpletuner.helpers.training.kohaku_fa_cute import qwen4

        return qwen4
    return None


def metal_conv_kernel(x, weight):
    if use_metal(x):
        from . import metal_conv

        if metal_conv.supports_causal_conv1d_silu(x, weight):
            return metal_conv
    return None


_HC_CLASSES: dict[type, type] = {}


def _short_conv(module, hidden_states, cache, **kwargs):
    if cache is None and (module.training or (hidden_states.is_cuda and not torch.is_grad_enabled())):
        weight = module.conv1d.weight.squeeze(1)
        kernels = layer_kernels(hidden_states, weight) or metal_conv_kernel(hidden_states, weight)
        if kernels is not None:
            return kernels.causal_conv1d_silu(hidden_states, weight, dilation=3)
    return type(module)._short_conv(module, hidden_states, cache, **kwargs)


def _ple_norm(module, x):
    # Inductor fuses the native RMS calculation with the gate and residual.
    if (module.training or (x.is_cuda and not torch.is_grad_enabled())) and not torch.compiler.is_compiling():
        kernels = layer_kernels(x, module.weight)
        if kernels is not None:
            return kernels.ple_rms_norm(x, module.weight)
    return type(module).forward(module, x)


def install_ple_kernels(layers):
    for layer in layers:
        ple = layer.ple
        if ple is None:
            continue
        conv = ple.conv1d
        if conv.kernel_size == (4,) and conv.dilation == (3,) and conv.bias is None:
            ple._short_conv = partial(_short_conv, ple)
        for norm in (ple.norm_key, ple.norm_query, ple.norm_conv):
            if norm.group_size == 2048 and norm.eps == 1e-6:
                norm.forward = partial(_ple_norm, norm)


if is_triton_available():
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _hc_norm_inject_kernel(
        X,
        NormW,
        InjW,
        InjS,
        OutNorm,
        OutInj,
        L,
        eps,
        INJ_INT8: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= L:
            return
        base_x = X + row * 8192
        base_out = OutNorm + row * 8192
        cols = tl.arange(0, 2048)

        acc0 = 0.0
        acc1 = 0.0
        acc2 = 0.0
        acc3 = 0.0
        for g in tl.static_range(4):
            off = g * 2048 + cols
            xg = tl.load(base_x + off).to(tl.float32)
            nw = 1.0 + tl.load(NormW + off).to(tl.float32)
            rrms = tl.rsqrt(tl.sum(xg * xg, axis=0) * (1.0 / 2048.0) + eps)
            yg = (xg * rrms * nw).to(tl.bfloat16)
            tl.store(base_out + off, yg)
            yg_f = yg.to(tl.float32)
            w0 = tl.load(InjW + 0 * 8192 + off).to(tl.float32)
            w1 = tl.load(InjW + 1 * 8192 + off).to(tl.float32)
            w2 = tl.load(InjW + 2 * 8192 + off).to(tl.float32)
            w3 = tl.load(InjW + 3 * 8192 + off).to(tl.float32)
            acc0 += tl.sum(yg_f * w0, axis=0)
            acc1 += tl.sum(yg_f * w1, axis=0)
            acc2 += tl.sum(yg_f * w2, axis=0)
            acc3 += tl.sum(yg_f * w3, axis=0)

        if INJ_INT8:
            acc0 = acc0 * tl.load(InjS + 0).to(tl.float32)
            acc1 = acc1 * tl.load(InjS + 1).to(tl.float32)
            acc2 = acc2 * tl.load(InjS + 2).to(tl.float32)
            acc3 = acc3 * tl.load(InjS + 3).to(tl.float32)

        tl.store(OutInj + row * 4 + 0, (2.0 / (1.0 + libdevice.exp(-acc0 * 0.25))).to(tl.bfloat16))
        tl.store(OutInj + row * 4 + 1, (2.0 / (1.0 + libdevice.exp(-acc1 * 0.25))).to(tl.bfloat16))
        tl.store(OutInj + row * 4 + 2, (2.0 / (1.0 + libdevice.exp(-acc2 * 0.25))).to(tl.bfloat16))
        tl.store(OutInj + row * 4 + 3, (2.0 / (1.0 + libdevice.exp(-acc3 * 0.25))).to(tl.bfloat16))

    @triton.jit
    def _hc_up_sigmoid_mix_bf16_kernel(
        act_desc,
        w_desc,
        normed_desc,
        out_desc,
        M,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        m_off = pid_m * BM
        n_off = pid_n * BN
        a = act_desc.load([m_off, 0])
        mixed = tl.zeros((BM, BN), dtype=tl.float32)
        for s in range(4):
            n_stream = s * 2048 + n_off
            w = w_desc.load([n_stream, 0])
            nv = normed_desc.load([m_off, n_stream]).to(tl.float32)
            acc = tl.dot(a, tl.trans(w))
            sig = 1.0 / (1.0 + tl.math.exp2(acc * (-1.4426950408889634)))
            mixed += sig * nv
        out_desc.store([m_off, n_off], (mixed * 0.25).to(tl.bfloat16))

    @triton.jit
    def _hc_up_sigmoid_mix_i8_kernel(
        act_desc,
        AS,
        w_desc,
        WS,
        normed_desc,
        out_desc,
        M,
        BM: tl.constexpr,
        BN: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        m_off = pid_m * BM
        n_off = pid_n * BN
        a = act_desc.load([m_off, 0])
        offs_m = m_off + tl.arange(0, BM)
        a_s = tl.load(AS + offs_m, mask=offs_m < M, other=0.0)
        mixed = tl.zeros((BM, BN), dtype=tl.float32)
        for s in range(4):
            n_stream = s * 2048 + n_off
            w = w_desc.load([n_stream, 0])
            nv = normed_desc.load([m_off, n_stream]).to(tl.float32)
            acc = tl.dot(a, tl.trans(w), out_dtype=tl.int32)
            w_s = tl.load(WS + n_stream + tl.arange(0, BN)).to(tl.float32)
            x = acc.to(tl.float32) * (a_s[:, None] * w_s[None, :])
            sig = 1.0 / (1.0 + tl.math.exp2(x * (-1.4426950408889634)))
            mixed += sig * nv
        out_desc.store([m_off, n_off], (mixed * 0.25).to(tl.bfloat16))


@torch.library.custom_op("simpletuner_qwen4::hc_norm_inject", mutates_args=())
def _hc_norm_inject_op(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    inj_w: torch.Tensor,
    inj_s: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = x.shape
    x_2d = x.reshape(-1, 8192).contiguous()
    if kohaku_enabled():
        from simpletuner.helpers.training.kohaku_fa_cute.qwen4_moe import _hopper, qwen4_hc_norm_inject

        if _hopper(x.device):
            out_norm, out_inj = qwen4_hc_norm_inject(x_2d, norm_w, inj_w, inj_s, eps)
            return out_norm.view(orig_shape), out_inj.view(*orig_shape[:-1], 4)
    rows = x_2d.shape[0]
    out_norm = torch.empty_like(x_2d)
    out_inj = torch.empty((rows, 4), device=x.device, dtype=torch.bfloat16)
    is_int8 = inj_s is not None
    scale_arg = inj_s.reshape(-1) if is_int8 else norm_w
    _hc_norm_inject_kernel[(rows,)](
        x_2d,
        norm_w.contiguous(),
        inj_w.contiguous(),
        scale_arg,
        out_norm,
        out_inj,
        rows,
        eps,
        INJ_INT8=is_int8,
        num_warps=4,
    )
    return out_norm.view(orig_shape), out_inj.view(*orig_shape[:-1], 4)


@_hc_norm_inject_op.register_fake
def _hc_norm_inject_fake(x, norm_w, inj_w, inj_s, eps):
    if x.is_cuda and kohaku_enabled():
        from simpletuner.helpers.training.kohaku_fa_cute.qwen4_moe import _hopper, _int8_extension

        if _hopper(x.device):
            _int8_extension()
    return torch.empty_like(x), x.new_empty((*x.shape[:-1], 4))


@torch.library.custom_op("simpletuner_qwen4::hc_up_sigmoid_mix", mutates_args=())
def _hc_up_sigmoid_mix_op(
    act: torch.Tensor,
    w: torch.Tensor,
    w_s: torch.Tensor | None,
    normed: torch.Tensor,
) -> torch.Tensor:
    from triton.tools.tensor_descriptor import TensorDescriptor

    orig_prefix = act.shape[:-1]
    act_2d = act.reshape(-1, 256).contiguous()
    normed_2d = normed.reshape(-1, 8192).contiguous()
    m = act_2d.shape[0]
    out = torch.empty((m, 2048), device=act.device, dtype=torch.bfloat16)
    if w_s is not None:
        from simpletuner.helpers.training.kohaku_fa_cute.qwen4_moe import _int8_extension

        bm, bn = 128, 64
        a_i8, a_s = _int8_extension().quant_per_row(act_2d)
        act_d = TensorDescriptor.from_tensor(a_i8, [bm, 256])
        w_d = TensorDescriptor.from_tensor(w.contiguous(), [bn, 256])
        n_d = TensorDescriptor.from_tensor(normed_2d, [bm, bn])
        o_d = TensorDescriptor.from_tensor(out, [bm, bn])
        grid = (2048 // bn, triton.cdiv(m, bm))
        _hc_up_sigmoid_mix_i8_kernel[grid](
            act_d, a_s, w_d, w_s.reshape(-1).contiguous(), n_d, o_d, m, BM=bm, BN=bn, num_warps=8, num_stages=3
        )
    else:
        bm, bn = 128, 128
        act_d = TensorDescriptor.from_tensor(act_2d, [bm, 256])
        w_d = TensorDescriptor.from_tensor(w.contiguous(), [bn, 256])
        n_d = TensorDescriptor.from_tensor(normed_2d, [bm, bn])
        o_d = TensorDescriptor.from_tensor(out, [bm, bn])
        grid = (2048 // bn, triton.cdiv(m, bm))
        _hc_up_sigmoid_mix_bf16_kernel[grid](
            act_d, w_d, n_d, o_d, m, BM=bm, BN=bn, num_warps=8, num_stages=2
        )
    return out.view(*orig_prefix, 2048)


@_hc_up_sigmoid_mix_op.register_fake
def _hc_up_sigmoid_mix_fake(act, w, w_s, normed):
    if w_s is not None and act.is_cuda and kohaku_enabled():
        from simpletuner.helpers.training.kohaku_fa_cute.qwen4_moe import _hopper, _int8_extension

        if _hopper(act.device):
            _int8_extension()
    return act.new_empty((*act.shape[:-1], 2048))


def _hc_mix_up(module, act, hyper_input_normed):
    up_mod = module.input_mix_weight_up
    rows = act.numel() // 256 if act.shape[-1] == 256 else 0
    if rows >= 256 and up_mod.bias is None and up_mod.in_features == 256 and up_mod.out_features == 8192:
        from simpletuner.helpers.training.kohaku_fa_cute.qwen4_moe import _hopper

        if _hopper(act.device):
            from .memory import extract_int8_weight

            up_pair = extract_int8_weight(up_mod)
            if (
                up_pair is not None
                and up_pair[0].dtype == torch.int8
                and up_pair[0].is_contiguous()
                and up_pair[0].device == act.device
                and up_pair[1].is_contiguous()
                and up_pair[1].device == act.device
            ):
                return _hc_up_sigmoid_mix_op(act, up_pair[0], up_pair[1], hyper_input_normed)
            if (
                type(up_mod) is nn.Linear
                and type(up_mod.weight) is nn.Parameter
                and up_mod.weight.dtype == torch.bfloat16
                and up_mod.weight.device == act.device
            ):
                return _hc_up_sigmoid_mix_op(act, up_mod.weight, None, hyper_input_normed)
    input_mix_weight = torch.sigmoid(up_mod(act))
    input_mix_weight = input_mix_weight.unflatten(-1, (module.hc_count, module.hidden_size))
    return (input_mix_weight * hyper_input_normed.unflatten(-1, (module.hc_count, module.hidden_size))).mean(dim=-2)


@torch.compiler.assume_constant_result
def _has_triton():
    return is_triton_available()


def _hyper_connection(module, hyper_input, base_cls=None):
    inj_mod = module.block_inject_weight
    if (
        not torch.is_grad_enabled()
        and hyper_input.is_cuda
        and hyper_input.dtype == torch.bfloat16
        and hyper_input.shape[-1] == 8192
        and module.hc_count == 4
        and module.hidden_size == 2048
        and inj_mod is not None
        and inj_mod.bias is None
        and kohaku_enabled()
        and _has_triton()
    ):
        from .memory import extract_int8_weight

        pair = extract_int8_weight(inj_mod)
        if pair is not None:
            inj_w, inj_s = pair
            if (
                inj_w.dtype == torch.int8
                and inj_w.is_contiguous()
                and inj_w.device == hyper_input.device
                and inj_s.is_contiguous()
                and inj_s.device == hyper_input.device
            ):
                hyper_input_normed, injection_weights = _hc_norm_inject_op(
                    hyper_input, module.hc_norm.weight, inj_w, inj_s, float(module.hc_norm.eps)
                )
                input_mix_weight = F.silu(module.input_mix_weight_down(hyper_input_normed) / module.hc_count)
                mixed_input = _hc_mix_up(module, input_mix_weight, hyper_input_normed)
                return mixed_input, hyper_input, injection_weights
        elif (
            type(inj_mod) is nn.Linear
            and type(inj_mod.weight) is nn.Parameter
            and inj_mod.weight.dtype == torch.bfloat16
            and inj_mod.weight.device == hyper_input.device
        ):
            hyper_input_normed, injection_weights = _hc_norm_inject_op(
                hyper_input, module.hc_norm.weight, inj_mod.weight, None, float(module.hc_norm.eps)
            )
            input_mix_weight = F.silu(module.input_mix_weight_down(hyper_input_normed) / module.hc_count)
            mixed_input = _hc_mix_up(module, input_mix_weight, hyper_input_normed)
            return mixed_input, hyper_input, injection_weights
    orig_cls = base_cls if base_cls is not None else type(module)
    return orig_cls.forward(module, hyper_input)


def _get_hc_class(base_cls):
    if getattr(base_cls, "_qwen4_hc_wrapped", False):
        return base_cls
    cls = _HC_CLASSES.get(base_cls)
    if cls is None:
        def forward(self, hyper_input):
            return _hyper_connection(self, hyper_input, base_cls=base_cls)

        cls = type(
            f"_Qwen4Fast{base_cls.__name__}",
            (base_cls,),
            {"forward": forward, "_qwen4_hc_wrapped": True},
        )
        _HC_CLASSES[base_cls] = cls
    return cls


def install_hyper_connection_kernels(layers):
    for layer in layers:
        for attr in ("attn_hyper_connection", "mlp_hyper_connection"):
            hc = getattr(layer, attr, None)
            if hc is not None and getattr(hc, "block_inject_weight", None) is not None:
                if isinstance(hc, nn.Module):
                    hc.__class__ = _get_hc_class(type(hc))
                else:
                    hc.forward = partial(_hyper_connection, hc)
