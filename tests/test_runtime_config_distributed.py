import json
import os
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def _rank(rank, root):
    os.environ.pop("SIMPLETUNER_SKIP_TORCH", None)
    import torch
    import torch.distributed as dist

    from simpletuner.helpers.training.runtime_config import RuntimeConfigController
    from simpletuner.helpers.training.runtime_config.journal import RuntimeJournal, connect_controller
    from simpletuner.helpers.training.runtime_config.registry import Interval
    from tests.test_runtime_config import trainer

    dist.init_process_group("gloo", init_method=(root / "rendezvous").as_uri(), world_size=2, rank=rank)
    try:
        job = trainer()
        job.accelerator = SimpleNamespace(num_processes=2, is_main_process=rank == 0, device=torch.device("cpu"))
        db = root / "journal.sqlite"
        if rank == 0:
            server = RuntimeJournal(db)
            server.begin("execution")
        dist.barrier()
        ctrl = RuntimeConfigController(job)
        with patch.dict(os.environ, SIMPLETUNER_RUNTIME_CONFIG_DB=str(db), SIMPLETUNER_RUNTIME_EXECUTION="execution"):
            connect_controller(ctrl)
        model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(2, 1))
        optimizer = torch.optim.AdamW(model.parameters())

        def submit(step, changes):
            if not rank:
                server.enqueue(
                    dict(request_id=str(step), execution_id="execution", expected_revision=ctrl.revision, changes=changes), 5
                )
            optimizer.zero_grad()
            model(torch.ones(1, 2)).sum().backward()
            optimizer.step()
            ctrl.apply_pending(step)

        ctrl.apply_pending(0)
        submit(1, {"checkpoint_step_interval": 5})
        assert job.config.checkpoint_step_interval == 5 and ctrl.revision == 1
        if rank:
            job.validation = None
        submit(2, {"validation_steps": 2, "checkpoint_step_interval": 7})
        assert job.config.checkpoint_step_interval == 5 and ctrl.revision == 1
        original = Interval.apply

        def fail_on_peer(handler, trainer, change):
            original(handler, trainer, change)
            if rank:
                raise ValueError("Peer rejected change")

        with patch.object(Interval, "apply", fail_on_peer):
            submit(3, {"checkpoint_step_interval": 7})
        assert job.config.checkpoint_step_interval == 5 and ctrl.revision == 1
        if not rank:
            assert [entry["status"] for entry in server.history()] == ["failed", "rejected", "applied"]
            server.close()
        ctrl.channel.close()
    finally:
        dist.destroy_process_group()


def _resume_rank(rank, root):
    os.environ.pop("SIMPLETUNER_SKIP_TORCH", None)
    import torch
    import torch.distributed as dist

    from simpletuner.helpers.training.runtime_config import RuntimeConfigController
    from simpletuner.helpers.training.runtime_config.journal import RuntimeJournal, connect_controller
    from tests.test_runtime_config import request, trainer

    dist.init_process_group(
        "gloo", init_method=(root / "resume").as_uri(), world_size=2, rank=rank, timeout=timedelta(seconds=30)
    )
    try:
        checkpoint = root / str(rank)
        checkpoint.mkdir()
        first = request(checkpoint_step_interval=5)
        second = dict(request(validation_steps=8), expected_revision=1, request_id="second")
        history = [
            dict(revision=1, global_step=3, request=first),
            dict(revision=2, global_step=6, request=second),
        ]
        for case in ("overrides", "applied_step", "recovery", "matched"):
            original = RuntimeConfigController(trainer())
            interval = 7 if rank and case == "overrides" else 5
            step = 4 if rank and case == "applied_step" else 3
            original.execute(request(checkpoint_step_interval=interval), step)
            original.save(checkpoint)
            job = trainer()
            job.accelerator = SimpleNamespace(num_processes=2, is_main_process=rank == 0, device=torch.device("cpu"))
            ctrl = RuntimeConfigController(job)
            ctrl.restore(checkpoint)
            db = root / f"{case}.sqlite"
            if not rank:
                server = RuntimeJournal(db)
                server.begin(case)
            recovery = history[:1] if rank and case == "recovery" else history
            with (
                patch.dict(
                    os.environ,
                    SIMPLETUNER_RUNTIME_CONFIG_DB=str(db),
                    SIMPLETUNER_RUNTIME_EXECUTION=case,
                    SIMPLETUNER_RUNTIME_RECOVERY=json.dumps(recovery),
                ),
                patch.object(ctrl, "execute", wraps=ctrl.execute) as execute,
            ):
                if case == "matched":
                    connect_controller(ctrl)
                    execute.assert_called_once_with(second, 6)
                    assert ctrl.revision == 2 and ctrl.applied_step == 6
                    assert job.config.checkpoint_step_interval == 5 and job.config.validation_steps == 8
                    ctrl.channel.close()
                    if not rank:
                        assert server.snapshot()["revision"] == 2
                else:
                    with unittest.TestCase().assertRaisesRegex(RuntimeError, "Ranks disagree"):
                        connect_controller(ctrl)
                    execute.assert_not_called()
                    if not rank:
                        assert not server.ready()
            if not rank:
                server.close()
    finally:
        dist.destroy_process_group()


class DistributedRuntimeTests(unittest.TestCase):
    def test_collective_commit_reject_and_rollback(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as root:
            mp.spawn(_rank, args=(Path(root),), nprocs=2)

    def test_resume_requires_matching_checkpoint_and_recovery(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as root:
            mp.spawn(_resume_rank, args=(Path(root),), nprocs=2)
