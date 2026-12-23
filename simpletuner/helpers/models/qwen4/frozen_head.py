"""Chunked cross entropy for Qwen4's frozen BF16 vocabulary projection."""

import torch
import triton
import triton.language as tl


@triton.jit
def _tile_stats(logits, maxima, sums, VOCAB: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(logits + row * VOCAB + cols, mask=cols < VOCAB, other=-float("inf"))
    high = tl.max(x, 0)
    slot = row * tl.cdiv(VOCAB, BLOCK) + tile
    tl.store(maxima + slot, high)
    tl.store(sums + slot, tl.sum(tl.exp(x - high), 0))


@triton.jit
def _loss_and_gradient(
    logits,
    maxima,
    sums,
    labels,
    targets,
    losses,
    grad,
    total,
    VOCAB: tl.constexpr,
    BLOCK: tl.constexpr,
    REDUCE: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    tiles: tl.constexpr = tl.cdiv(VOCAB, BLOCK)
    slots = tl.arange(0, REDUCE)
    offsets = row * tiles + slots
    highs = tl.load(maxima + offsets, mask=slots < tiles, other=-float("inf"))
    parts = tl.load(sums + offsets, mask=slots < tiles, other=0.0)
    high = tl.max(highs, 0)
    denom = tl.sum(parts * tl.exp(highs - high), 0)
    if tile == 0:
        tl.store(losses + row, (high - tl.load(targets + row)) + tl.log(denom))

    cols = tile * BLOCK + tl.arange(0, BLOCK)
    offsets = row * VOCAB + cols
    x = tl.load(logits + offsets, mask=cols < VOCAB, other=-float("inf"))
    target = cols == tl.load(labels + row)
    dx = (tl.exp(x - high) / denom - target.to(tl.float32)) / total
    tl.store(grad + offsets, dx, mask=cols < VOCAB)


class FrozenHeadLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels):
        total = hidden.shape[0]
        vocab = weight.shape[0]
        chunk = min(512, total)
        block = 4096
        tiles = triton.cdiv(vocab, block)
        grad_hidden = torch.empty_like(hidden)
        losses = hidden.new_empty(total, dtype=torch.float32)
        logits = losses.new_empty((chunk, vocab))
        grad_chunk = losses.new_empty((chunk, hidden.shape[1]))
        grad_logits = hidden.new_empty((chunk, vocab))
        maxima = losses.new_empty((chunk, tiles))
        sums = torch.empty_like(maxima)

        # The head is frozen. Compute dHidden while each chunk is resident and save only that gradient.
        with torch.cuda.device(hidden.device):
            for start in range(0, total, chunk):
                rows = slice(start, start + chunk)
                n = hidden[rows].shape[0]
                torch.mm(hidden[rows], weight.T, out_dtype=torch.float32, out=logits[:n])
                targets = logits[:n].gather(1, labels[rows, None])
                grid = (n, tiles)
                _tile_stats[grid](logits, maxima, sums, vocab, block)
                _loss_and_gradient[grid](
                    logits,
                    maxima,
                    sums,
                    labels[rows],
                    targets,
                    losses[rows],
                    grad_logits,
                    total,
                    vocab,
                    block,
                    triton.next_power_of_2(tiles),
                )
                # A BF16 output lets cuBLASLt round partial sums across the vocabulary.
                torch.mm(grad_logits[:n], weight, out_dtype=torch.float32, out=grad_chunk[:n])
                grad_hidden[rows].copy_(grad_chunk[:n])
        ctx.save_for_backward(grad_hidden)
        return losses.mean()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        return ctx.saved_tensors[0] * grad_output, None, None
