"""Compare Qwen4 LoRA learning curves while varying only per-layer embedding (PLE) precision.

Pass a local Qwen4 checkpoint and separate UTF-8 training and validation files.
Each update consumes a fresh contiguous sequence. Validation always uses the
unmodified SimpleTuner model and teacher-forced next-token predictions.
The JSONL summary measures mean validation loss over updates and the first
of two consecutive checks at least 1% below the initial validation loss.

Example with local model files and separate WikiText-2 raw splits

    python scripts/benchmark_qwen4_convergence.py --model models/qwen4 \
        --train-text train.txt --validation-text validation.txt --output curves.jsonl
"""

import argparse
import hashlib
import json
import math
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
from peft import LoraConfig, get_peft_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simpletuner.helpers.models.qwen4.checkpointing import compile_decoder_layers
from simpletuner.helpers.models.qwen4.memory import offload_ngram_tables
from simpletuner.helpers.models.qwen4.model import Qwen4, load_processor
from simpletuner.helpers.models.qwen4.training import Qwen4TrainingModel
from simpletuner.helpers.training.attention_backend import AttentionBackendController, AttentionPhase

MODES = ("reference", "repeat", "rounded", "bf16")


def sequences(tokenizer, path, count, length):
    ids = tokenizer.tokenize_segment(path.read_text(encoding="utf-8"), allow_special=False)
    needed = count * length
    if len(ids) < needed:
        raise ValueError(f"{path.name} has {len(ids)} tokens, need {needed}")
    return torch.tensor(ids[:needed], dtype=torch.long).view(count, length)


@contextmanager
def residual_precision(layers, mode):
    def cast_update(module, inputs, output):
        if inputs[0].dtype != torch.bfloat16 or output.dtype != torch.float32:
            raise RuntimeError("Expected a BF16 residual and an FP32 PLE update")
        rounded = output.bfloat16()
        return rounded.float() if mode == "rounded" else rounded

    if mode not in MODES:
        raise ValueError(mode)
    with ExitStack() as stack:
        if mode in ("rounded", "bf16"):
            for layer in layers:
                if layer.ple is not None:
                    stack.enter_context(layer.ple.register_forward_hook(cast_update))
        yield


def load_model(path, rank):
    base = Qwen4TrainingModel.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True, use_kernels=False
    )
    base.config.use_cache = base.config.text_config.use_cache = False
    layers = base.model.language_model.layers
    if sum(layer.ple is not None for layer in layers) != 1:
        raise ValueError("This comparison requires a single PLE injection")
    offload_ngram_tables(layers)
    base.enable_gradient_checkpointing()
    model = get_peft_model(
        base.cuda(),
        LoraConfig(
            r=rank,
            lora_alpha=rank,
            target_modules=Qwen4.DEFAULT_LORA_TARGET,
            exclude_modules=Qwen4.DEFAULT_LORA_EXCLUDE_TARGETS,
            lora_dropout=0.0,
            bias="none",
        ),
    )
    AttentionBackendController.apply(
        SimpleNamespace(model_family="qwen4", attention_mechanism="kohaku-fa-auto"), AttentionPhase.TRAIN
    )
    # Keep the intervention outside the compiled regions so changing hooks cannot reuse a stale graph.
    compile_decoder_layers([layer for layer in layers if layer.ple is None], backend="inductor")
    base.model.visual.cpu()
    return model


@torch.no_grad()
def reset_adapters(parameters, seed):
    # Key by decoder projection so adapter initialization is independent of traversal order.
    for name, param in parameters.items():
        key = name.split(".layers.")[-1]
        if "lora_A." in key:
            digest = hashlib.sha256(key.encode()).digest()
            generator = torch.Generator().manual_seed(int.from_bytes(digest[:7], "little") + seed)
            initial = torch.empty(param.shape, dtype=torch.float32)
            param.copy_(torch.nn.init.kaiming_uniform_(initial, a=math.sqrt(5), generator=generator))
        elif "lora_B." in key:
            param.zero_()
        else:
            raise ValueError(f"Unexpected trainable parameter {name}")
        param.grad = None


@torch.no_grad()
def evaluate(base, validation):
    base.eval()
    weight = base.lm_head.weight
    losses, predictions = [], []
    for row in validation.split(1):
        with torch.autocast(row.device.type, dtype=torch.bfloat16):
            states = base.model(input_ids=row, attention_mask=torch.ones_like(row), use_cache=False, return_dict=True)
        # Bound the vocabulary projection and keep evaluation independent of the training loss kernel.
        hidden = states.last_hidden_state[0, :-1].to(weight.dtype)
        for x, target in zip(hidden.split(256), row[0, 1:].split(256), strict=True):
            logits = torch.mm(x, weight.T, out_dtype=torch.float32)
            losses.append(torch.nn.functional.cross_entropy(logits, target, reduction="none"))
            predictions.append(logits.argmax(-1))
    prediction = torch.cat(predictions)
    accuracy = (prediction == validation[:, 1:].reshape(-1)).float().mean()
    return {"loss": torch.cat(losses).mean().item(), "accuracy": accuracy.item()}, prediction.cpu()


def summarize(curve):
    threshold = curve[0][1] * 0.99
    area = 0.0
    reached = None
    for (start, left), (end, right) in zip(curve, curve[1:]):
        area += (end - start) * (left + right) / 2
        if reached is None and max(left, right) <= threshold:
            reached = start
    return {"mean_validation_loss": area / curve[-1][0], "step_to_one_percent_drop": reached}


def backward(model, row, mode):
    # The same hook must cover both forward and activation checkpoint replay.
    with residual_precision(model.get_base_model().model.language_model.layers, mode):
        with torch.autocast(row.device.type, dtype=torch.bfloat16):
            loss = model(input_ids=row, attention_mask=torch.ones_like(row), labels=row)
        loss.backward()
    return loss.detach()


def run_seed(model, train, validation, seed, interval, lr, emit):
    base = model.get_base_model()
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    reference = {}
    for mode in MODES:
        curve = []
        torch.manual_seed(seed)
        reset_adapters(params, seed)
        optimizer = torch.optim.AdamW(params.values(), lr=lr, weight_decay=0.0, fused=True)
        for step in range(len(train) + 1):
            if step % interval == 0 or step == len(train):
                with torch.compiler.set_stance("force_eager"):
                    metrics, predictions = evaluate(base, validation)
                curve.append((step, metrics["loss"]))
                if mode == "reference":
                    reference[step] = predictions
                disagreement = (predictions != reference[step]).float().mean().item()
                emit("validation", seed=seed, mode=mode, step=step, disagreement=disagreement, **metrics)
                model.train()
            if step == len(train):
                break
            optimizer.zero_grad(set_to_none=True)
            loss = backward(model, train[step : step + 1], mode)
            if step == 0:
                grad = torch.cat([p.grad.flatten() for name, p in params.items() if "lora_B." in name]).cpu().double()
                if mode == "reference":
                    first_grad = grad
                cast = first_grad.bfloat16().double()
                emit(
                    "gradient",
                    seed=seed,
                    mode=mode,
                    cosine=torch.nn.functional.cosine_similarity(first_grad, grad, dim=0).item(),
                    cosine_after_cast=torch.nn.functional.cosine_similarity(cast, grad, dim=0).item(),
                    reference_cast_changes=(first_grad != cast).sum().item(),
                    relative_l2=((first_grad - grad).norm() / first_grad.norm()).item(),
                    opposite_sign=((first_grad * grad) < 0).double().mean().item(),
                )
            optimizer.step()
            emit("train", seed=seed, mode=mode, step=step + 1, loss=loss.item())
        emit("summary", seed=seed, mode=mode, **summarize(curve))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--train-text", type=Path, required=True)
    parser.add_argument("--validation-text", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--eval-every", type=int, default=6)
    parser.add_argument("--validation-sequences", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Use a BF16 CUDA device for Qwen4 training and the FP32 output projection")
    if args.length < 2 or min(args.steps, args.eval_every, args.validation_sequences, args.rank) < 1:
        parser.error("Need at least two tokens per sequence and positive step, interval, validation and rank counts")
    if args.lr <= 0 or not math.isfinite(args.lr):
        parser.error("The learning rate must be positive and finite")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds for independent adapter initializations")
    if args.train_text.samefile(args.validation_text):
        parser.error("Provide separate training and validation text")

    with args.output.open("x") as stream:

        def emit(event, **metrics):
            print(json.dumps(dict(event=event, **metrics), allow_nan=False), file=stream, flush=True)

        processor, _ = load_processor(args.model)
        train = sequences(processor.tokenizer, args.train_text, args.steps, args.length)
        validation = sequences(processor.tokenizer, args.validation_text, args.validation_sequences, args.length)
        if (validation[:, None] == train[None, :]).all(-1).any():
            parser.error("A validation sequence also appears in training")
        emit(
            "setup",
            gpu=torch.cuda.get_device_name(),
            model_config_hash=hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest(),
            steps=args.steps,
            length=args.length,
            eval_every=args.eval_every,
            validation_sequences=args.validation_sequences,
            seeds=args.seeds,
            rank=args.rank,
            lr=args.lr,
            train_hash=hashlib.sha256(train.numpy().tobytes()).hexdigest(),
            validation_hash=hashlib.sha256(validation.numpy().tobytes()).hexdigest(),
        )
        torch.backends.cuda.enable_cudnn_sdp(False)
        model = load_model(args.model, args.rank)
        train, validation = train.cuda(), validation.cuda()
        # Triton benchmarks several backward kernels on first use. Tune with the smaller
        # residual before allocating FP32 checkpoints. No optimizer update is made.
        model.train()
        backward(model, train[:1], "bf16")
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        for seed in args.seeds:
            run_seed(model, train, validation, seed, args.eval_every, args.lr, emit)


if __name__ == "__main__":
    main()
