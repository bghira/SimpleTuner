"""Best-effort local storage for neighborhood CuTe TVM FFI programs."""

import json
import logging
import os
import platform
import stat
import sys
from contextlib import ExitStack
from functools import lru_cache
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

_LOG = logging.getLogger(__name__)


def _directory():
    override = os.getenv("KOHAKUFA_NEIGHBORHOOD_CACHE_DIR")
    if override == "" or os.name != "posix":
        return None
    # Honor requests to bypass caching or collect fresh compiler artifacts.
    for name in (
        "NO_CACHE",
        "DISABLE_FILE_CACHING",
        "DRYRUN",
        "JIT_TIME_PROFILING",
        "KEEP",
        "KEEP_IR",
        "KEEP_PTX",
        "KEEP_CUBIN",
        "KEEP_SASS",
    ):
        if os.getenv("CUTE_DSL_" + name, "").strip().lower() not in ("", "0", "off", "false", "no"):
            return None
    if override:
        return Path(override).expanduser()
    root = Path(os.getenv("XDG_CACHE_HOME", ""))
    if not root.is_absolute():
        root = Path.home() / ".cache"
    return root / "kohakufa_cute" / "neighborhood"


def _source_digest(root):
    # Include shared owners, their helpers, and both sides of the launcher ABI.
    digest = sha256()
    sources = ("kernels.py", "blackwell.py", "launch.py", "native.py", "native.cpp")
    for path in sorted(root.glob("neighborhood_*.py")) + [root / name for name in sources]:
        digest.update(path.name.encode())
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _build_identity():
    import cutlass
    import torch
    import tvm_ffi
    from cuda.bindings import driver

    status, driver_version = driver.cuDriverGetVersion()
    if status != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError("Could not identify the CUDA driver")
    return (
        _source_digest(Path(__file__).parent),
        sys.platform,
        platform.machine(),
        sys.implementation.cache_tag,
        torch.__version__,
        torch.version.cuda,
        # CuTe 4.8 auto-detects the compilation target from visible device 0.
        # A different GPU can own this invocation on a heterogeneous host.
        torch.cuda.get_device_capability(0) if not os.getenv("CUTE_DSL_ARCH") else None,
        cutlass.__version__,
        tvm_ffi.__version__,
        version("cuda-bindings"),
        driver_version,
    )


def _key(signature):
    options = sorted((name, value) for name, value in os.environ.items() if name.startswith("CUTE_DSL_"))
    # torch.Size and the schedule tuples are sequences. Only dtypes need str.
    data = json.dumps((_build_identity(), options, signature), default=str, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


def _ensure_directory(path):
    # Cached objects are executable. Never follow links or change permissions
    # on an existing cache location.
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise PermissionError("Unsafe neighborhood cache directory")


def _locked_entry(root, key, stack):
    import fcntl

    _ensure_directory(root)
    entry = root / key
    _ensure_directory(entry)
    # Independent keys can compile concurrently. Closing this descriptor also
    # releases the lock on a failed compile or a process exit.
    fd = os.open(entry, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    stack.callback(os.close, fd)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return entry


def _checksum(path, key):
    with path.open("rb") as stream:
        return file_digest(stream, lambda: sha256(key.encode())).digest()


def _load(entry, symbol, load_module):
    obj, checksum = entry / "kernel.o", entry / "checksum"
    for path in (obj, checksum):
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022 or not info.st_size:
            return None
    if checksum.read_bytes() != _checksum(obj, entry.name):
        return None
    # The returned TVM FFI function keeps the module's execution engine alive.
    return load_module(str(obj), enable_tvm_ffi=True)[symbol]


def _publish(entry, symbol, function):
    with TemporaryDirectory(dir=entry) as staging:
        obj, checksum = Path(staging) / "kernel.o", Path(staging) / "checksum"
        function.export_to_c(str(obj), function_name=symbol)
        checksum.write_bytes(_checksum(obj, entry.name))
        obj.chmod(0o600)
        checksum.chmod(0o600)
        # Publish the checksum last. An interrupted pair is a miss on restart.
        obj.replace(entry / obj.name)
        checksum.replace(entry / checksum.name)


def load_or_compile(signature, compile_kernel, load_module):
    """Called only on a process-local miss, under the requested CUDA device."""
    with ExitStack() as stack:
        entry = None
        try:
            root = _directory()
            if root is not None:
                key = _key(signature)
                symbol = "neighborhood_" + key
                entry = _locked_entry(root, key, stack)
                function = _load(entry, symbol, load_module)
                if function is not None:
                    _LOG.debug("Loaded neighborhood kernel %s", key)
                    return function
        except FileNotFoundError:
            pass
        except Exception:
            _LOG.debug("Could not load neighborhood kernel", exc_info=True)

        # Never catch a real compilation or launch error as a cache failure.
        function = compile_kernel()
        if entry is not None:
            try:
                _publish(entry, symbol, function)
                _LOG.debug("Saved neighborhood kernel %s", key)
            except Exception:
                _LOG.debug("Could not save neighborhood kernel", exc_info=True)
        return function
