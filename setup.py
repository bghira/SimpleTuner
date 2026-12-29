#!/usr/bin/env python3

# flake8: noqa: E501

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import find_packages, setup


def run_command(cmd):
    """Run a command and return True if successful, False otherwise"""
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        return result.returncode == 0
    except:
        return False


def detect_platform():
    """Detect platform using same logic as train.sh"""
    # Check for Darwin (macOS)
    if platform.system() == "Darwin":
        return "apple"

    # Check for NVIDIA GPU
    if run_command("nvidia-smi > /dev/null 2>&1"):
        return "cuda"

    # Check for ROCm
    if run_command("rocm-smi > /dev/null 2>&1"):
        return "rocm"

    # Check for ROCm environment variables (additional detection)
    if any(env in os.environ for env in ["ROCM_PATH", "HIP_PATH", "ROCM_HOME"]):
        return "rocm"

    # Check if ROCm tools exist
    if shutil.which("rocminfo") or shutil.which("rocm-smi"):
        return "rocm"

    # Default to CPU to avoid pulling incorrect GPU packages
    return "cpu"


def get_version():
    """Read version from simpletuner/__init__.py"""
    try:
        with open("simpletuner/__init__.py") as f:
            for line in f:
                if line.startswith("__version__"):
                    return line.split("=")[1].strip().strip('"').strip("'")
    except:
        pass
    return "3.0.0"


def _python_tag() -> str:
    """Return the CPython ABI tag for the current interpreter."""
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


PYTORCH_DEPENDENCIES = [
    # Diffusers 0.43 Kolors imports torch.jit.script, removed in PyTorch 2.16.
    "torch>=2.15.0,<2.16",
    "torchvision>=0.29.2",
    "torchaudio>=2.11.1",
]

TORCHAO_DEPENDENCY = "torchao>=0.18.0,<0.19.0"
CUTE_ATTENTION_DEPENDENCIES = ["nvidia-cutlass-dsl[cu13]>=4.8.1,<4.9", "apache-tvm-ffi>=0.1.14,<0.2", "ninja>=1.11"]
TRANSFORMERENGINE_DEPENDENCY = "transformer_engine[pytorch]>=2.21.0,<2.22.0"


def build_cuda_nightly_wheel_url(package: str, version: str) -> str:
    """Build a CUDA 13.2 nightly URL using each package's published wheel ABI."""
    base_url = os.environ.get("SIMPLETUNER_CUDA_NIGHTLY_BASE_URL", "https://download.pytorch.org/whl/nightly/cu132")
    platform_tag = os.environ.get("SIMPLETUNER_CUDA_NIGHTLY_PLATFORM_TAG", "manylinux_2_28_x86_64")
    abi_tag = f"{_python_tag()}-{_python_tag()}" if package == "torch" else "py3-none"
    filename = f"{package}-{version}%2Bcu132-{abi_tag}-{platform_tag}.whl"
    return f"{package} @ {base_url}/{filename}"


CAPTIONING_DEPENDENCIES = ["caption-flow[vllm]>=0.5.7"]


CUDA_PYTORCH_DEPENDENCIES = (
    "torch==2.15.0+cu132",
    "torchvision==0.29.2+cu132",
    "torchaudio==2.11.1+cu132",
)


def get_cuda_dependencies(pytorch_dependencies=CUDA_PYTORCH_DEPENDENCIES):
    """Get CUDA 13.2 dependencies from the cu132 PyTorch index."""
    return [
        *pytorch_dependencies,
        *CUTE_ATTENTION_DEPENDENCIES,
        "bitsandbytes>=0.50.2",
        "deepspeed>=0.20.0",
        TORCHAO_DEPENDENCY,
        "nvidia-ml-py>=12.555",
    ]


def get_cuda_nightly_dependencies():
    """Get CUDA 13.2 nightly wheels; PyTorch supplies its matching Triton/runtime."""
    versions = {
        "torch": os.environ.get("SIMPLETUNER_CUDA_NIGHTLY_TORCH_VERSION", "2.16.0.dev20261113"),
        "torchvision": os.environ.get("SIMPLETUNER_CUDA_NIGHTLY_TORCHVISION_VERSION", "0.30.0.dev20261113"),
        "torchaudio": os.environ.get("SIMPLETUNER_CUDA_NIGHTLY_TORCHAUDIO_VERSION", "2.11.0.dev20261113"),
    }
    return get_cuda_dependencies([build_cuda_nightly_wheel_url(package, version) for package, version in versions.items()])


def get_rocm_dependencies():
    """Get the ROCm 10.0 wheels and Python-only TorchAO from the ROCm and CPU indices."""
    # PyTorch supplies triton-rocm; generic triton would overwrite the same Python package.
    return [
        "torch==2.15.0+rocm10.0",
        "torchvision==0.29.2+rocm10.0",
        "torchaudio==2.11.1+rocm10.0",
        "torchao==0.17.0+cpu",
    ]


def get_apple_dependencies():
    return [
        *PYTORCH_DEPENDENCIES,
        TORCHAO_DEPENDENCY,
    ]


def get_cpu_dependencies():
    return [
        *PYTORCH_DEPENDENCIES,
        TORCHAO_DEPENDENCY,
    ]


PLATFORM_DEPENDENCIES = {
    "cuda": get_cuda_dependencies(),
    "rocm": get_rocm_dependencies(),
    "apple": get_apple_dependencies(),
    "cpu": get_cpu_dependencies(),
}


def get_platform_dependencies():
    """Get dependencies based on detected platform"""
    detected_platform = detect_platform()

    # Allow override via environment variable
    platform_override = os.environ.get("SIMPLETUNER_PLATFORM", detected_platform)

    print(f"Detected platform: {detected_platform}")
    if platform_override != detected_platform:
        print(f"Platform overridden to: {platform_override}")

    platform_to_use = platform_override

    # Base PyTorch dependencies
    deps = PLATFORM_DEPENDENCIES.get(platform_to_use, PLATFORM_DEPENDENCIES["cpu"])
    print(f"Installing {platform_to_use.upper()} dependencies...")
    return deps


def _collect_package_files(*directories: str):
    """Collect package data files relative to the simpletuner package."""
    collected = []
    package_root = Path("simpletuner")
    for directory in directories:
        root = Path(directory)
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file():
                try:
                    relative = path.relative_to(package_root)
                except ValueError:
                    # Skip files outside package root
                    continue
                collected.append(str(relative))
    return collected


# Base dependencies (minimal, works on all platforms)
base_deps = [
    "diffusers>=0.43.0",
    "transformers>=5.27.1",
    "datasets>=3.0.1",
    "wandb>=0.21.0",
    "requests>=2.32.4",
    "pillow>=13.0.0",
    "trainingsample==0.5.1",
    "accelerate>=1.15.0",
    "filelock>=3.16.1",
    "safetensors>=0.5.3",
    "open-clip-torch>=2.26.1",
    "iterutils>=0.1.6",
    "scipy>=1.11.1",
    "boto3>=1.35.83",
    "pandas>=2.2.3",
    "botocore>=1.35.83",
    "skrample>=0.7.0,<0.8.0",
    "torchsde>=0.2.6",
    "torchmetrics>=1.1.1",
    "colorama>=0.4.6",
    "windows-curses; platform_system == 'Windows'",
    "wcwidth>=0.9.5",
    "numpy>=2.2.0",
    "num2words>=0.5.13",
    "peft>=0.21.3",
    "tensorboard>=2.18.0",
    "py3langid>=0.2.2",
    "pypinyin>=0.50.0",
    "sentencepiece>=0.2.0",
    "tiktoken>=0.13.0",
    "hangul-romanize>=0.1.0",
    "optimum-quanto>=0.2.7",
    "lycoris-lora>=4.1.3",
    "kernels>=0.19.1,<0.20.0",
    "torch-optimi>=0.2.1",
    "librosa>=0.10.2",
    # Numba 0.63.0b1 allows NumPy 2.6 but uses the removed np.row_stack when librosa loads.
    "numba>=0.63.0",
    "faiss-cpu>=1.13.0,<2",
    "onnxruntime-directml>=1.24.4,<2; platform_system == 'Windows'",
    "praat-parselmouth>=0.4.5,<1",
    "scikit-learn>=1.6.0,<2",
    "soundfile>=0.13.0,<1",
    "huggingface-hub-rvc>=0.1.4",
    "demucs>=4.0.1",
    "lyricsgenius>=3.0.1",
    "mutagen>=1.47.0",
    "loguru>=0.7.2",
    "toml>=0.10.2",
    "fastapi[standard]>=0.115.0",
    "sse-starlette>=1.6.5",
    "atomicwrites>=1.4.1",
    "ijson>=3.3.0",
    "beautifulsoup4>=4.12.3",
    "prodigy-plus-schedule-free>=1.9.2",
    "tokenizers>=0.21.0",
    "huggingface-hub>=0.34.3",
    "imageio-ffmpeg>=0.6.0",
    "imageio[pyav]>=2.37.0",
    "hf-xet>=1.1.5",
    "peft-singlora>=0.2.0",
    "vector-quantize-pytorch>=1.27.15",
    "mup>=1.0.0",
    "cryptography>=41.0.0",
    "torchcodec>=0.17.0",
    "sdnq>=0.2.3",
    "aiosqlite>=0.19.0",
    "aiohttp>=3.9.0",
    "httpx>=0.28.0",
    "icmplib>=3.0.4,<4",
    "psutil>=5.9.0",
    "webshart>=0.9.10",
]

# Nightly CUDA extras contain direct URLs that PyPI rejects, so only include them
# for editable / local installs, not when building distributable wheels / sdists.
_is_building_dist = any(arg in sys.argv for arg in ("bdist_wheel", "sdist", "build"))

# Optional extras
extras_require = {
    "jxl": ["pillow-jxl-plugin>=1.3.1"],
    "captioning": list(CAPTIONING_DEPENDENCIES),
    "captioning-cuda13": list(CAPTIONING_DEPENDENCIES),
    "cuda13-captioning": list(CAPTIONING_DEPENDENCIES),
    "transformerengine": [TRANSFORMERENGINE_DEPENDENCY],
    "transformerengine-cuda13": [TRANSFORMERENGINE_DEPENDENCY, *get_cuda_dependencies()],
    "cuda13-transformerengine": [TRANSFORMERENGINE_DEPENDENCY, *get_cuda_dependencies()],
    "dev": [
        "selenium>=4.0.0",
        "coverage>=7.0.0",
        "black>=23.0.0",
        "isort>=5.12.0",
        "flake8>=6.0.0",
        "mypy>=1.0.0",
        "pre-commit>=3.0.0",
    ],
    "test": ["selenium>=4.0.0", "coverage>=7.0.0"],
    "docs": [
        "zensical>=0.0.19",
    ],
    # Platform-specific extras - user must choose one
    "cuda": list(PLATFORM_DEPENDENCIES["cuda"]),
    "cuda13": list(PLATFORM_DEPENDENCIES["cuda"]),
    "rocm": get_rocm_dependencies(),
    "apple": list(PLATFORM_DEPENDENCIES["apple"]),
    "cpu": list(PLATFORM_DEPENDENCIES["cpu"]),
    # State backend extras for multi-node deployments
    "state-postgresql": ["asyncpg>=0.29.0"],
    "state-mysql": ["aiomysql>=0.2.0"],
    "state-redis": ["redis>=5.0.0"],
    "state-all": ["asyncpg>=0.29.0", "aiomysql>=0.2.0", "redis>=5.0.0"],
    "kubernetes": ["kubernetes>=36.0.3,<37.0.0"],
    # All non-platform extras combined
    "all": [
        "pillow-jxl-plugin>=1.3.1",
        "selenium>=4.0.0",
        "coverage>=7.0.0",
        "black>=23.0.0",
        "isort>=5.12.0",
        "flake8>=6.0.0",
    ],
}

if not _is_building_dist:
    extras_require["cuda-nightly"] = get_cuda_nightly_dependencies()
    extras_require["cuda13-nightly"] = get_cuda_nightly_dependencies()

# Read long description
try:
    with open("README.md", "r", encoding="utf-8") as fh:
        long_description = fh.read()
except:
    long_description = "Stable Diffusion 2.x and XL tuner."

setup(
    name="simpletuner",
    version=get_version(),
    description="Stable Diffusion 2.x and XL tuner.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="bghira",
    # license handled by pyproject.toml
    packages=find_packages(),
    include_package_data=True,
    package_data={
        "simpletuner": [
            *_collect_package_files(
                "simpletuner/templates",
                "simpletuner/static",
                "simpletuner/config",
                "simpletuner/documentation",
                "simpletuner/cloudflare_relay",
            ),
            "helpers/ramtorch/LICENSE",
        ],
    },
    python_requires=">=3.12,<3.14",
    install_requires=base_deps,
    extras_require=extras_require,
    entry_points={
        "console_scripts": [
            "simpletuner=simpletuner.cli:main",
            "simpletuner-train=simpletuner.train:main",
            "simpletuner-configure=simpletuner.configure:main",
            "simpletuner-inference=simpletuner.inference:main",
            "simpletuner-server=simpletuner.service_worker:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: GNU Affero General Public License v3",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Multimedia :: Graphics",
    ],
    keywords="stable-diffusion machine-learning deep-learning pytorch cuda rocm",
    url="https://github.com/bghira/SimpleTuner",
    project_urls={
        "Bug Reports": "https://github.com/bghira/SimpleTuner/issues",
        "Source": "https://github.com/bghira/SimpleTuner",
        "Documentation": "https://github.com/bghira/SimpleTuner/blob/main/README.md",
    },
)

if __name__ == "__main__":
    print("SimpleTuner Setup")
    print("================")
    print(f"Detected platform: {detect_platform()}")
    print(f"Python version: {sys.version}")
    print(f"Platform: {platform.platform()}")
    print("\nInstall with a platform extra:")
    print("  pip install '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132     # CUDA 13.2")
    print("  pip install '.[cuda13]' --extra-index-url https://download.pytorch.org/whl/cu132   # CUDA 13.2")
    print(
        "  pip install --no-build-isolation '.[cuda13-transformerengine]' --extra-index-url https://download.pytorch.org/whl/cu132  # Build prerequisites: documentation/INSTALL.md"
    )
    print(
        "  pip install '.[rocm]' --extra-index-url https://download.pytorch.org/whl/rocm10.0 --extra-index-url https://download.pytorch.org/whl/cpu   # ROCm"
    )
    print("  pip install '.[apple]'                                                              # macOS")
    print("  pip install '.[cpu]'                                                                # CPU only")
    print("  pip install '.[captioning]'                                                         # CaptionFlow integration")
    print(
        "  pip install '.[cuda13,captioning]' --extra-index-url https://download.pytorch.org/whl/cu132  # CUDA 13 + CaptionFlow"
    )
