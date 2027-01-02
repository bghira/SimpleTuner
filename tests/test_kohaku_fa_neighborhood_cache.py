"""Neighborhood programs must be reusable without retaining invocation state."""

import os
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch

from simpletuner.helpers.training.kohaku_fa_cute import neighborhood_cache as cache


class _Program:
    def export_to_c(self, path, *, function_name):
        Path(path).write_text(function_name)


def _load(path, *, enable_tvm_ffi):
    if not enable_tvm_ffi:
        raise ValueError("Expected a TVM FFI object")
    return {Path(path).read_text(): "loaded"}


def _worker():
    def compile_kernel():
        # Exclusive creation also catches two workers compiling the same key.
        (cache._directory() / "compiled").touch(exist_ok=False)
        return _Program()

    with patch.object(cache, "_build_identity", return_value=("test",)):
        program = cache.load_or_compile(("forward",), compile_kernel, _load)
        print("compiled" if isinstance(program, _Program) else program)


@unittest.skipUnless(os.name == "posix", "Local executable cache requires POSIX locks")
class NeighborhoodCacheTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / "programs"
        self.enterContext(patch.dict(os.environ, KOHAKUFA_NEIGHBORHOOD_CACHE_DIR=str(self.root)))
        for name in tuple(os.environ):
            if name.startswith("CUTE_DSL_"):
                del os.environ[name]
        self.build = self.enterContext(patch.object(cache, "_build_identity", return_value=("test",)))
        self.compile = Mock(side_effect=_Program)
        self.load = Mock(side_effect=_load)

    def call(self, *signature):
        return cache.load_or_compile(signature, self.compile, self.load)

    def test_two_processes_share_one_export(self):
        command = [sys.executable, "-c", "from tests.test_kohaku_fa_neighborhood_cache import _worker; _worker()"]

        def run():
            return subprocess.check_output(command, text=True, timeout=90).strip()

        with ThreadPoolExecutor(max_workers=2) as pool:
            workers = [pool.submit(run) for _ in range(2)]
            self.assertCountEqual([worker.result() for worker in workers], ["compiled", "loaded"])
        self.assertEqual(self.call("forward"), "loaded")
        self.compile.assert_not_called()

    def test_specializations_and_builds_do_not_collide(self):
        descriptor = (torch.float16, torch.Size((1, 2, 105, 64)), (13440, 6720, 64, 1), 16)
        args = (
            ("GPU", (8, 9), 128),
            "forward",
            (15, 7),
            (3, 4),
            (descriptor,) * 14,
            (32, 32, 32),
            (False, False, False),
            "weighted_dq_reconstructed_dk",
            "column_staged",
        )
        changes = (
            ("GPU", (9, 0), 128),
            "backward",
            (7, 15),
            (3, 3),
            (descriptor,) * 13 + ((*descriptor[:-1], 2),),
            (32, 32, 64),
            (True, False, True),
            "baseline",
            "direct",
        )
        self.assertIsInstance(self.call(*args), _Program)
        for index, value in enumerate(changes):
            with self.subTest(index=index):
                self.assertIsInstance(self.call(*args[:index], value, *args[index + 1 :]), _Program)
        for i, value in enumerate((torch.bfloat16, (2, 1, 105, 64), (13440, 6720, 128, 1), 8)):
            altered = descriptor[:i] + (value,) + descriptor[i + 1 :]
            self.assertIsInstance(self.call(*args[:4], (altered,) * 14, *args[5:]), _Program)
        with patch.dict(os.environ, CUTE_DSL_ARCH="sm_89"):
            self.assertIsInstance(self.call(*args), _Program)
        self.assertEqual(self.call(*args), "loaded")
        self.build.return_value = ("changed",)
        self.assertIsInstance(self.call(*args), _Program)

    def test_source_content_not_mtime_invalidates_the_key(self):
        self.root.mkdir()
        for name in ("kernels.py", "blackwell.py", "launch.py", "native.py", "native.cpp", "neighborhood_kernels.py"):
            (self.root / name).write_text("before")
        for name in ("kernels.py", "neighborhood_kernels.py"):
            path = self.root / name
            initial = cache._source_digest(self.root)
            stamp = path.stat().st_mtime_ns
            path.write_text("edited")
            os.utime(path, ns=(stamp, stamp))
            self.assertNotEqual(initial, cache._source_digest(self.root))

    def test_corrupt_and_incomplete_entries_are_rebuilt_before_loading(self):
        self.call()
        obj = next(self.root.glob("*/kernel.o"))
        obj.write_bytes(b"damaged")
        self.assertIsInstance(self.call(), _Program)
        obj.with_name("checksum").unlink()
        self.assertIsInstance(self.call(), _Program)
        self.load.assert_not_called()
        self.assertEqual(self.call(), "loaded")
        self.load.side_effect = RuntimeError("unsupported object")
        self.assertIsInstance(self.call(), _Program)
        self.assertEqual(self.compile.call_count, 4)

    def test_object_and_checksum_are_bound_to_their_specialization(self):
        self.call("forward")
        self.call("backward")
        first = self.root / cache._key(("forward",))
        second = self.root / cache._key(("backward",))
        for name in ("kernel.o", "checksum"):
            (second / name).write_bytes((first / name).read_bytes())
        self.assertIsInstance(self.call("backward"), _Program)
        self.load.assert_not_called()

    def test_unsafe_or_unavailable_directory_never_loads_code(self):
        self.root.write_text("occupied")
        self.assertIsInstance(self.call(), _Program)
        self.assertEqual(self.root.read_text(), "occupied")
        self.root.unlink()
        self.call()
        self.root.chmod(0o777)
        self.assertIsInstance(self.call(), _Program)
        self.assertEqual(self.root.stat().st_mode & 0o777, 0o777)
        self.root.chmod(0o700)
        link = self.root.with_name("link")
        link.symlink_to(self.root, target_is_directory=True)
        with patch.dict(os.environ, KOHAKUFA_NEIGHBORHOOD_CACHE_DIR=str(link)):
            self.assertIsInstance(self.call(), _Program)
        self.load.assert_not_called()

    def test_export_failure_does_not_mask_compilation_or_leave_partial_object(self):
        def fail(program, path, *, function_name):
            Path(path).write_bytes(b"partial")
            raise OSError("out of space")

        with patch.object(_Program, "export_to_c", fail):
            self.assertIsInstance(self.call(), _Program)
        self.assertEqual(list(self.root.rglob("*.o")), [])
        self.compile.side_effect = RuntimeError("compile failed")
        with self.assertRaisesRegex(RuntimeError, "compile failed"):
            self.call()
        self.assertEqual(self.compile.call_count, 2)

    def test_default_directory_override_disable_and_compiler_diagnostics(self):
        with patch.dict(os.environ, XDG_CACHE_HOME=str(self.root)):
            del os.environ["KOHAKUFA_NEIGHBORHOOD_CACHE_DIR"]
            self.assertEqual(cache._directory(), self.root / "kohakufa_cute" / "neighborhood")
        for name, value in (
            ("KOHAKUFA_NEIGHBORHOOD_CACHE_DIR", ""),
            ("CUTE_DSL_DISABLE_FILE_CACHING", "1"),
            ("CUTE_DSL_NO_CACHE", "true"),
            ("CUTE_DSL_KEEP", "ptx,cubin"),
        ):
            with patch.dict(os.environ, {name: value}):
                self.assertIsInstance(self.call(), _Program)
        self.build.assert_not_called()
        self.assertFalse(self.root.exists())


def _cuda_worker(reuse):
    import cutlass.cute as cute

    from simpletuner.helpers.training.kohaku_fa_cute import neighborhood_attention

    def forbid_compile(*args, **kwargs):
        raise AssertionError("A fresh process recompiled a cached neighborhood kernel")

    torch.manual_seed(381)
    if reuse:
        cute.compile = forbid_compile
    inputs = [torch.randn(1, 2, 35, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    output = neighborhood_attention(*inputs, spatial_shape=(5, 7), window_size=3)
    gradients = torch.autograd.grad(output, inputs, torch.randn_like(output))
    tensors = [x.detach().cpu() for x in (output, *gradients)]
    expected = cache._directory() / "cold.pt"
    if reuse:
        for a, b in zip(tensors, torch.load(expected, weights_only=True), strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    else:
        torch.save(tensors, expected)


@unittest.skipUnless(os.name == "posix" and torch.cuda.is_available(), "Requires CUDA and POSIX")
class NeighborhoodDiskReuseTests(unittest.TestCase):
    def test_fresh_process_forward_and_backward(self):
        with TemporaryDirectory() as root:
            env = dict(os.environ, KOHAKUFA_NEIGHBORHOOD_CACHE_DIR=root)
            for reuse in (False, True):
                code = f"from tests.test_kohaku_fa_neighborhood_cache import _cuda_worker; _cuda_worker({reuse})"
                subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=300)
                self.assertEqual(len(list(Path(root).glob("*/kernel.o"))), 2)
