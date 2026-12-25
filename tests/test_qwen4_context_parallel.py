import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import Qwen4MoeConfig

from simpletuner.helpers.data_backend.caption_sampler import RecordSampler
from simpletuner.helpers.models.qwen4 import indexed_attention
from simpletuner.helpers.models.qwen4.context_parallel import Qwen4Context
from simpletuner.helpers.models.qwen4.training import Qwen4TrainingModel
from simpletuner.helpers.training.context_parallel import (
    apply_standalone_context_parallel,
    build_context_parallel_topology,
    configure_cp_only_accelerator,
    scale_standalone_context_parallel_loss,
)


def _model():
    config = Qwen4MoeConfig(
        text_config=dict(
            vocab_size=128,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=4,
            linear_num_value_heads=8,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            num_experts=4,
            num_experts_per_tok=2,
            hc_count=2,
            hc_lowrank=16,
            layer_types=["linear_attention", "indexed_attention"],
            ple_layer_ids=[1],
            heads_per_ngram=2,
            ngram_vocab_size_base=73,
            indexer_head_dim=16,
            indexer_budget=8,
            indexer_compress_ratio=4,
            rope_parameters=dict(
                rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.5, mrope_section=[2, 1, 1]
            ),
            eos_token_id=2,
            pad_token_id=0,
        ),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=32, num_heads=4, out_hidden_size=64, patch_size=4),
        image_token_id=125,
        video_token_id=126,
        vision_start_token_id=124,
        vision_end_token_id=127,
    )
    config._attn_implementation = "sdpa"
    return Qwen4TrainingModel(config).train()


def _compare(rank, size, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, world_size=size, rank=rank, timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(17)
        accelerator = SimpleNamespace(num_processes=size, process_index=rank, device=torch.device("cpu"))
        topology = build_context_parallel_topology(SimpleNamespace(), size, size, "allgather")
        configure_cp_only_accelerator(accelerator, topology)
        case = unittest.TestCase()
        reference = _model()
        model = _model()
        model.load_state_dict(reference.state_dict())
        case.assertTrue(apply_standalone_context_parallel(accelerator, model, topology))
        case.assertFalse(apply_standalone_context_parallel(accelerator, model, topology))
        model.set_gradient_checkpointing_interval(2)
        model.enable_gradient_checkpointing()
        wrapped = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True)
        shard_lengths = []
        model.model.language_model.layers[-1].mlp.register_forward_pre_hook(
            lambda layer, args: shard_lengths.append(args[0].shape[1])
        )
        for length in [37, 7, 42, 1031, 2047, 4096]:
            shard_lengths.clear()
            ids = torch.randint(3, 120, (2, length))
            mask = torch.ones_like(ids)
            mask[1, -3:] = 0
            labels = ids.masked_fill(~mask.bool(), -100)
            labels[:, : (length + size - 1) // size] = -100
            inputs = dict(input_ids=ids, attention_mask=mask, labels=labels)
            if length == 7:
                labels[:, :-1] = -100
            if length == 42:
                # Split an image across shards, with video in the same batch.
                ids[0, 19:23] = 125
                ids[1, 3] = 126
                labels[0, 19:23] = -100
                labels[1, 3] = -100
                inputs.update(
                    mm_token_type_ids=ids.eq(125).int() + 2 * ids.eq(126).int(),
                    pixel_values=torch.randn(16, 96),
                    image_grid_thw=torch.tensor([[1, 4, 4]]),
                    pixel_values_videos=torch.randn(4, 96),
                    video_grid_thw=torch.tensor([[1, 2, 2]]),
                )
            reference.zero_grad()
            model.zero_grad()
            expected = reference(**inputs)
            expected.backward()
            if length == 2047:
                # Padding produces four whole tiles. Each rank should do the same total causal work.
                with patch.object(indexed_attention, "_attention_tile", wraps=indexed_attention._attention_tile) as tile:
                    actual = wrapped(**inputs)
                ends = [call.args[2].shape[-2] for call in tile.call_args_list]
                case.assertEqual(ends, [512, 2048] if rank == 0 else [1536, 1024])
            else:
                actual = wrapped(**inputs)
            scale_standalone_context_parallel_loss(actual, topology).backward()
            case.assertEqual(set(shard_lengths), {(length + size - 1) // size})
            torch.testing.assert_close(actual, expected)
            for (name, x), y in zip(reference.named_parameters(), model.parameters(), strict=True):
                torch.testing.assert_close(x.grad, y.grad, atol=3e-6, rtol=2e-4, msg=lambda msg: f"{name}: {msg}")
            if rank == 0:
                with torch.no_grad():
                    torch.testing.assert_close(model.eval()(**inputs), expected)
                model.train()
            dist.barrier()

        # The Clef-2 head uses spans across the entire sequence, including both sides of a shard boundary.
        reference.zero_grad()
        model.zero_grad()
        ids = torch.randint(3, 120, (2, 37))
        inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), hidden_states_only=True)
        expected = reference(**inputs)
        actual = wrapped(**inputs)
        torch.testing.assert_close(actual, expected)

        def score(states):
            return (states[:, :12].mean(1) * states[:, 12:].mean(1)).sum(-1).mean()

        score(expected).backward()
        scale_standalone_context_parallel_loss(score(actual), topology).backward()
        for (name, x), y in zip(reference.named_parameters(), model.parameters(), strict=True):
            torch.testing.assert_close(x.grad, y.grad, atol=3e-6, rtol=2e-4, msg=lambda msg: f"{name}: {msg}")
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Requires Gloo")
class Qwen4ContextParallelTests(unittest.TestCase):
    def test_sampler_splits_by_data_replica(self):
        metadata = Mock()
        metadata.list_metadata_ids.return_value = list(range(8))
        for rank in range(4):
            mesh = Mock()
            mesh.get_local_rank.return_value = rank % 2
            accelerator = SimpleNamespace(
                num_processes=4,
                process_index=rank,
                torch_device_mesh=mesh,
                parallelism_config=SimpleNamespace(cp_enabled=True, cp_size=2, dp_replicate_size=2),
            )
            sampler = RecordSampler("text", metadata, accelerator, 2, shuffle=False)
            self.assertEqual(list(iter(sampler)), [(0, 2), (4, 6)] if rank < 2 else [(1, 3), (5, 7)])

    def test_incompatible_recurrent_head_count(self):
        group = Mock()
        group.size.return_value = 3
        with self.assertRaisesRegex(ValueError, "head counts"):
            _model().enable_context_parallel(group)

    def test_compiled_collectives_are_reused_on_checkpoint_thread(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        dist.init_process_group("gloo", init_method=(Path(tmp) / "init").as_uri(), world_size=1, rank=0)
        self.addCleanup(dist.destroy_process_group)
        cp = Qwen4Context(dist.group.WORLD)
        graphs = []

        def backend(graph, inputs):
            graphs.append(graph)
            return graph.forward

        def forward(x):
            heads = cp.to_heads(x).unflatten(-1, (1, 2))
            return cp.gather(x, 1) + cp.to_sequence(heads).flatten(-2)

        inputs = torch.randn(1, 3, 2, requires_grad=True)
        compiled = torch.compile(forward, fullgraph=True, backend=backend, isolate_recompiles=True)
        # The backward worker does not inherit the forward thread's config overrides.
        with torch.compiler.config.patch(compile_on_one_rank=False):
            expected = compiled(inputs)
        with ThreadPoolExecutor(max_workers=1) as pool:
            actual = pool.submit(compiled, inputs).result()
        self.assertEqual(len(graphs), 1)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), inputs)[0], torch.full_like(inputs, 2))

    def test_two_rank_loss_and_gradients(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_compare, args=(2, (Path(tmp) / "init").as_uri()), nprocs=2, join=True)
