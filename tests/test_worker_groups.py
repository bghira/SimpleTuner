import unittest

from simpletuner.simpletuner_sdk.server.models.worker import Worker, WorkerStatus, WorkerType
from simpletuner.simpletuner_sdk.server.services.worker_groups import resolve_worker_group


class WorkerGroupTests(unittest.TestCase):
    def test_mixed_models_require_opt_in_and_multinode_cuda_workers(self):
        workers = [
            Worker(
                worker_id=name,
                name=name,
                worker_type=WorkerType.PERSISTENT,
                status=WorkerStatus.IDLE,
                token_hash="",
                user_id=1,
                gpu_info={"name": name, "count": 8, "accelerator": "cuda", "distributed_address": name.lower()},
            )
            for name in ("H200", "H100")
        ]
        ids = ["H100", "H200"]
        with self.assertRaisesRegex(ValueError, "different GPU model"):
            resolve_worker_group(ids, workers)
        self.assertEqual(resolve_worker_group(ids, workers, allow_mixed_gpu_models=True), workers[::-1])
        workers[0].gpu_info["accelerator"] = "mps"
        with self.assertRaisesRegex(ValueError, "multi-node CUDA"):
            resolve_worker_group(ids, workers, allow_mixed_gpu_models=True)

    def test_configured_rendezvous_address_qualifies_worker_for_group(self):
        workers = [
            Worker(
                worker_id=name,
                name=name,
                worker_type=WorkerType.PERSISTENT,
                status=WorkerStatus.IDLE,
                token_hash="",
                user_id=1,
                gpu_info={"name": "H200", "count": 2, "accelerator": "cuda"},
                distributed_address_override=f"{name}.example",
            )
            for name in ("lead", "member")
        ]
        self.assertEqual(resolve_worker_group(["lead", "member"], workers), workers)
        workers[0].distributed_address_override = None
        with self.assertRaisesRegex(ValueError, "multi-node CUDA"):
            resolve_worker_group(["lead", "member"], workers)
