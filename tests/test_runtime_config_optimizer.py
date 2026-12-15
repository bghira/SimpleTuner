import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from optimi import AdamW

from simpletuner.helpers.training.runtime_config import RuntimeConfigController
from simpletuner.helpers.training.runtime_config.optimization import GradientLimit
from tests.test_runtime_config import request, trainer


def build():
    job = trainer()
    job.config.optimizer = "optimi-adamw"
    job.config.lr_scheduler = "constant"
    job.config.is_lr_scheduler_disabled = False
    job.config.grad_clip_method = "norm"
    job.config.max_grad_norm = 2.0
    job.config.learning_rate = job.lr = 1e-4
    job.sidecar_optimizer = None
    job.accelerator = SimpleNamespace(state=SimpleNamespace(deepspeed_plugin=None))
    parameters = [torch.nn.Parameter(torch.ones(2)) for _ in range(2)]
    job.optimizer = AdamW([{"params": [parameters[0]]}, {"params": [parameters[1]], "lr": 2e-5}], lr=job.lr)
    job.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(job.optimizer, lambda _: 1.0)
    return job


class OptimizationControls(unittest.TestCase):
    def setUp(self):
        self.job = build()
        self.controller = RuntimeConfigController(self.job)

    def assert_rates(self, job, rates):
        self.assertEqual(job.lr_scheduler.base_lrs, rates)
        self.assertEqual(job.lr_scheduler.get_last_lr(), rates)
        for group, rate in zip(job.optimizer.param_groups, rates, strict=True):
            self.assertEqual((group["lr"], group["initial_lr"]), (rate, rate))
        self.assertEqual(job.lr, rates[0])

    def test_groups_survive_real_steps_and_restore(self):
        result = self.controller.execute(request(learning_rate=5e-5, max_grad_norm=0.25), 1)
        self.assertEqual(result["status"], "applied")
        job = self.job
        self.assert_rates(job, [5e-5, 1e-5])
        param = job.optimizer.param_groups[0]["params"][0]
        param.grad = torch.tensor([3.0, 4.0])
        torch.nn.utils.clip_grad_norm_([param], job.config.max_grad_norm)
        self.assertAlmostEqual(float(param.grad.norm()), 0.25, places=5)
        job.optimizer.step()
        job.lr_scheduler.step()
        self.assert_rates(job, [5e-5, 1e-5])
        with tempfile.TemporaryDirectory() as directory:
            self.controller.save(directory)
            resumed = build()
            resumed.optimizer.load_state_dict(job.optimizer.state_dict())
            resumed.lr_scheduler.load_state_dict(job.lr_scheduler.state_dict())
            RuntimeConfigController(resumed).restore(directory)
            resumed.optimizer.step()
            resumed.lr_scheduler.step()
            self.assert_rates(resumed, [5e-5, 1e-5])
            self.assertEqual(resumed.config.max_grad_norm, 0.25)

    def test_optimizer_transaction_rollback(self):
        with (
            self.assertLogs("simpletuner.helpers.training.runtime_config.controller", level="ERROR"),
            patch.object(GradientLimit, "apply", side_effect=ValueError),
        ):
            result = self.controller.execute(request(learning_rate=5e-5, max_grad_norm=0.25), 1)
        self.assertEqual(result["status"], "failed")
        self.assert_rates(self.job, [1e-4, 2e-5])
        self.assertEqual(self.job.config.learning_rate, 1e-4)

    def test_invalid_numeric_values(self):
        for value in (True, 0, -1, float("nan"), float("inf"), 10**400):
            self.assertEqual(self.controller.execute(request(learning_rate=value), 1)["status"], "rejected")
        self.assertEqual(self.controller.revision, 0)

    def test_unavailable_paths(self):
        config = self.job.config
        config.lr_scheduler = "constant_with_warmup"
        self.assertNotIn("learning_rate", self.controller.snapshot()["settings"])
        config.lr_scheduler = "constant"
        for key, value in (
            ("optimizer", "prodigy"),
            ("use_deepspeed_optimizer", True),
            ("fsdp_enable", True),
            ("optimizer_release_gradients", True),
        ):
            with patch.object(config, key, value, create=True):
                self.assertEqual(self.controller.execute(request(learning_rate=2e-4), 1)["status"], "rejected")
                self.assertEqual(self.controller.execute(request(max_grad_norm=0.5), 1)["status"], "rejected")
