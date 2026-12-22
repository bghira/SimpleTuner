"""Token-major Qwen4 primitives for the training path."""

from functools import lru_cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.memory import SmemAllocator


class CausalConv:
    """Each thread slides four coefficients over one channel, reversing time for dX."""

    def __init__(self, dilation, backward):
        self.dilation = dilation
        self.backward = backward
        self.tokens = 16

    @cute.jit
    def __call__(self, x: cute.Tensor, w: cute.Tensor, pre: cute.Tensor, out: cute.Tensor, stream: cuda.CUstream):
        tiles = cute.ceil_div(x.shape[1], self.tokens * self.dilation) * self.dilation
        self.kernel(x, w, pre, out).launch(
            grid=(tiles * x.shape[0], cute.ceil_div(x.shape[2], 128), 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, x, w, pre, out):
        tid, _, _ = cute.arch.thread_idx()
        tile, group, _ = cute.arch.block_idx()
        c = group * 128 + tid
        length = x.shape[1]
        tiles = cute.ceil_div(length, self.tokens * self.dilation) * self.dilation
        b, part = (tile // tiles).to(cutlass.Int64), tile % tiles
        start = part // self.dilation * self.tokens * self.dilation + part % self.dilation
        if c < x.shape[2]:
            coeff = cute.make_rmem_tensor((4,), cutlass.Float32)
            window = cute.make_rmem_tensor((4,), cutlass.Float32)
            for k in cutlass.range_constexpr(4):
                coeff[k] = w[c, k].to(cutlass.Float32)
                window[k] = cutlass.Float32(0)
            for i in cutlass.range_constexpr(self.tokens + 3):
                pos = start + (i - 3) * self.dilation
                t = length - 1 - pos if self.backward else pos
                value = cutlass.Float32(0)
                if pos >= 0 and pos < length:
                    value = x[b, t, c].to(cutlass.Float32)
                    if cutlass.const_expr(self.backward):
                        z = pre[b, t, c].to(cutlass.Float32)
                        s = 1.0 / (1.0 + cute.math.exp(-z))
                        value = (value * (s * (1.0 + z * (1.0 - s)))).to(cutlass.BFloat16).to(cutlass.Float32)
                for k in cutlass.range_constexpr(3):
                    window[k] = window[k + 1]
                window[3] = value
                if cutlass.const_expr(i >= 3):
                    if pos < length:
                        total = cutlass.Float32(0)
                        for k in cutlass.range_constexpr(4):
                            total += window[k] * coeff[k]
                        if cutlass.const_expr(not self.backward):
                            pre[b, t, c] = total.to(cutlass.BFloat16)
                            z = total.to(cutlass.BFloat16).to(cutlass.Float32)
                            total = z / (1.0 + cute.math.exp(-z))
                        out[b, t, c] = total.to(cutlass.BFloat16)


@cute.jit
def _warp_sum(value):
    for i in cutlass.range_constexpr(5):
        value += cute.arch.shuffle_sync_bfly(value, offset=16 >> i, mask=-1, mask_and_clamp=31)
    return value


class Normalize:
    """A warp for GDN L2, four cooperating warps for each PLE RMS group."""

    def __init__(self, rms, backward):
        self.rms = rms
        self.backward = backward
        self.threads = 128 if rms else 32

    @cute.jit
    def __call__(self, x: cute.Tensor, param: cute.Tensor, other: cute.Tensor, out: cute.Tensor, stream: cuda.CUstream):
        self.kernel(x, param, other, out).launch(grid=(x.shape[0], 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def reduce(self, value, shared, tid, slot: cutlass.Constexpr):
        value = _warp_sum(value)
        if cutlass.const_expr(self.rms):
            if tid % 32 == 0:
                shared[slot, tid // 32] = value
            cute.arch.sync_threads()
            value = cutlass.Float32(0)
            for i in cutlass.range_constexpr(4):
                value += shared[slot, i]
        return value

    @cute.kernel
    def kernel(self, x, param, other, out):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        row = row.to(cutlass.Int64)
        n = x.shape[1] // self.threads
        shared = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_layout((2, 4)))
        values = cute.make_rmem_tensor((n,), cutlass.Float32)
        factors = cute.make_rmem_tensor((n,), cutlass.Float32)
        squares = cutlass.Float32(0)
        dot = cutlass.Float32(0)
        for i in cutlass.range_constexpr(n):
            j = i * self.threads + tid
            v = x[row, j].to(cutlass.Float32)
            values[i] = v
            squares += v * v
            factor = cutlass.Float32(1)
            if cutlass.const_expr(self.rms):
                factor += param[row % param.shape[0], j].to(cutlass.Float32)
            if cutlass.const_expr(self.backward):
                factor *= other[row, j].to(cutlass.Float32)
                dot += factor * v
            factors[i] = factor
        scale = 1.0 / x.shape[1] if self.rms else 1.0
        inv = cute.math.rsqrt(self.reduce(squares, shared, tid, 0) * scale + 1.0e-6)
        if cutlass.const_expr(self.backward):
            dot = self.reduce(dot, shared, tid, 1) * scale * inv * inv * inv
        for i in cutlass.range_constexpr(n):
            j = i * self.threads + tid
            if cutlass.const_expr(self.backward):
                result = factors[i] * inv - values[i] * dot
            else:
                result = values[i] * inv * factors[i]
            out[row, j] = result.to(out.element_type)


class UnitLower:
    """Solve one unit triangular system per CTA, with a thread per right-hand side."""

    def __init__(self, size, reverse):
        self.reverse = reverse
        self.size = size

    @cute.jit
    def __call__(self, a: cute.Tensor, rhs: cute.Tensor, x: cute.Tensor, stream: cuda.CUstream):
        self.kernel(a, rhs, x).launch(grid=(rhs.shape[0], 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, a, rhs, x):
        tid, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        b = b.to(cutlass.Int64)
        mat = SmemAllocator().allocate_tensor(cutlass.Float32, cute.make_layout((64, 64), stride=(64, 1)))
        for i in cutlass.range_constexpr(32):
            r = i * 2 + tid // 64
            c = tid % 64
            mat[r, c] = a[b, r, c]
        cute.arch.sync_threads()
        for blk in cutlass.range(64 // self.size, unroll=1):
            col = cute.make_rmem_tensor((self.size,), cutlass.Float32)
            start = blk * self.size
            for i in cutlass.range_constexpr(self.size):
                row = 63 - start - i if self.reverse else start + i
                col[i] = rhs[b, row, tid]
            for prev in cutlass.range(blk, unroll=1):
                for j in cutlass.range_constexpr(self.size):
                    k = 63 - prev * self.size - j if self.reverse else prev * self.size + j
                    p = x[b, k, tid]
                    for i in cutlass.range_constexpr(self.size):
                        row = 63 - start - i if self.reverse else start + i
                        w = mat[k, row] if self.reverse else mat[row, k]
                        col[i] -= w * p
            for j in cutlass.range_constexpr(self.size):
                k = 63 - start - j if self.reverse else start + j
                x[b, k, tid] = col[j]
                for i in cutlass.range_constexpr(j + 1, self.size):
                    row = 63 - start - i if self.reverse else start + i
                    w = mat[k, row] if self.reverse else mat[row, k]
                    col[i] -= w * col[j]


@lru_cache(maxsize=64)
def _compile(device, kind, argument, backward, layouts):
    types = {torch.bfloat16: cutlass.BFloat16, torch.float32: cutlass.Float32}
    args = [
        make_fake_tensor(
            types[dtype],
            shape,
            stride=stride,
            memspace=cute.AddressSpace.gmem,
            assumed_align=2 if dtype == torch.bfloat16 else 4,
        )
        for dtype, shape, stride in layouts
    ]
    with torch.cuda.device(device):
        return cute.compile(
            kind(argument, backward), *args, make_fake_stream(use_tvm_ffi_env_stream=True), options="--enable-tvm-ffi"
        )


def launch(kind, argument, backward, *tensors):
    layouts = tuple((t.dtype, tuple(t.shape), t.stride()) for t in tensors)
    device = tensors[0].device
    with torch.cuda.device(device):
        _compile(device, kind, argument, backward, layouts)(*tensors)
