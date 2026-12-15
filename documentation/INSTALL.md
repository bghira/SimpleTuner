# Setup

## Installation

### Docker image

On a Linux x86-64 host with Docker configured for an NVIDIA GPU and a driver that supports CUDA 13.2, pull the [prebuilt SimpleTuner image](https://ghcr.io/bghira/simpletuner).

```bash
docker pull ghcr.io/bghira/simpletuner:5.2.0-cu132-vast.1
```

See the [Docker guide](DOCKER.md) to start the WebUI. On Windows, use Docker with WSL2.

### Pip installation method

You can simply install SimpleTuner using pip, which is recommended for most users:

```bash
# for CUDA
pip install 'simpletuner[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
# for CUDA 13.2 / Blackwell (NVIDIA B-series GPUs)
pip install 'simpletuner[cuda13]' --extra-index-url https://download.pytorch.org/whl/cu132
# for ROCm
pip install 'simpletuner[rocm]' --extra-index-url https://download.pytorch.org/whl/rocm10.0 --extra-index-url https://download.pytorch.org/whl/cpu
# for Apple Silicon
pip install 'simpletuner[apple]'
# for CPU-only (not recommended)
pip install 'simpletuner[cpu]'
# for JPEG XL support (optional)
pip install 'simpletuner[jxl]'

# development requirements (optional, only for submitting PRs or running tests)
pip install 'simpletuner[dev]'
```

Both `cuda` and `cuda13` select PyTorch 2.15 with CUDA 13.2. CUDA 12 is no longer supported by these extras. Use a driver compatible with CUDA 13.2. Apple Silicon and CPU installations also require PyTorch 2.15; TorchAO is updated to 0.18. The nightly aliases use CUDA 13.2 and share the `SIMPLETUNER_CUDA_NIGHTLY_*` overrides.

The ROCm extra selects PyTorch 2.15.0 for ROCm 10.0 and the Python-only TorchAO 0.17.0 wheel (`+cpu`). TorchAO still runs its PyTorch/Triton operations on AMD GPUs. PyTorch installs the matching `triton-rocm` package; do not install generic `triton` alongside it.

The `cuda` and `cuda13` extras include the CUTLASS DSL, TVM FFI, and Ninja dependencies for KohakuFA-CuTe. Have a C++20 compiler available; its extension builds on first use.

#### CUDA extensions {#cuda-extensions}

If you need to compile a CUDA extension, use a CUDA development image or install the CUDA toolkit that matches `torch.version.cuda`. The `cuda` and `cuda13` extras for SimpleTuner 5.2.0 install CUDA 13.2 wheels, so use a CUDA 13.2 toolkit. Keep `nvcc` on your `PATH` and set `CUDA_HOME` if the build needs the toolkit location.

#### Transformer Engine FP8

Transformer Engine builds against the installed PyTorch. Install the `cuda` extra above and a CUDA 13.2 development toolkit first, then run these commands in the active virtual environment. Adjust `CUDA_HOME` if your toolkit is installed elsewhere.

```bash
pip install setuptools wheel pybind11 cmake ninja
export CUDA_HOME=/usr/local/cuda-13.2
export CUDNN_PATH="$(python -c 'import nvidia.cudnn; print(next(iter(nvidia.cudnn.__path__)))')"
export CPLUS_INCLUDE_PATH="$(python -c 'import nvidia.nccl; print(next(iter(nvidia.nccl.__path__)))')/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
pip install --no-build-isolation 'simpletuner[cuda13-transformerengine]' --extra-index-url https://download.pytorch.org/whl/cu132
```

### Git repository method

For local development or testing, you can clone the SimpleTuner repository and set up the python venv:

```bash
git clone --branch=release https://github.com/bghira/SimpleTuner.git

cd SimpleTuner

python3.13 -m venv .venv

source .venv/bin/activate
```

> ℹ️ You can use your own custom venv path by setting `export VENV_PATH=/path/to/.venv` in your `config/config.env` file.

**Note:** We're currently installing the `release` branch here; the `main` branch may contain experimental features that might have better results or lower memory use.

Install SimpleTuner with automatic platform detection:

```bash
# Basic installation (auto-detects CUDA/ROCm/Apple)
pip install -e .

# With JPEG XL support
pip install -e .[jxl]
```

**Note:** The setup.py automatically detects your platform (CUDA/ROCm/Apple) and installs the appropriate dependencies.

#### NVIDIA Hopper / Blackwell follow-up steps

Optionally, Hopper (or newer) equipment can make use of FlashAttention3 for improved inference and training performance when making use of `torch.compile`

You'll need to run the following sequence of commands from your SimpleTuner directory, with your venv active:

```bash
git clone https://github.com/Dao-AILab/flash-attention
pushd flash-attention
  pushd hopper
    python setup.py install
  popd
popd
```

> ⚠️ Managing the flash_attn build is poorly-supported in SimpleTuner, currently. This can break on updates, requiring you to re-run this build procedure manually from time-to-time.

#### AMD ROCm follow-up steps

The following must be executed for an AMD MI300X to be useable:

```bash
apt install amd-smi-lib
pushd /opt/rocm/share/amd_smi
  python3 -m pip install --upgrade pip
  python3 -m pip install .
popd
```

> ℹ️ **ROCm acceleration defaults**: When SimpleTuner detects a HIP-enabled PyTorch build it automatically exports `PYTORCH_TUNABLEOP_ENABLED=1` (unless you already set it) so TunableOp kernels are available. On MI300/gfx94x devices we also set `HIPBLASLT_ALLOW_TF32=1` by default, enabling hipBLASLt’s TF32 paths without requiring manual environment tweaks.

### All platforms

- 2a. **Option One (Recommended)**: Run `simpletuner configure`
- 2b. **Option Two**: Copy `config/config.json.example` to `config/config.json` and then fill in the details.

> ⚠️ For users located in countries where Hugging Face Hub is not readily accessible, you should add `HF_ENDPOINT=https://hf-mirror.com` to your `~/.bashrc` or `~/.zshrc` depending on which `$SHELL` your system uses.

#### Multiple GPU training

On first launch, the WebUI shows detected devices in **GPU Configuration**. Under **GPU Launch Strategy**, choose one of these modes for local training.

- **Single GPU only**. Launch one training process.
- **Auto-detect available GPUs**. Use the detected GPUs.
- **Choose GPUs manually**. Select GPU IDs or set the process count if no devices are detected.
- **Use the GPU count specified in each environment**. Use the GPU count saved in the training environment.

Change the default later under **Settings → GPU Workers → Local GPU defaults**. In an environment’s **Hardware** tab, leave **Use global defaults** selected to inherit that policy. Clear it to choose a GPU count or GPU IDs for that environment. The per-environment count mode is labelled **Use the GPU count from each environment** in Settings.

##### Manual Configuration

If not using the WebUI, you can control GPU visibility directly in your `config.json`:

```json
{
  "accelerate_visible_devices": [0, 1, 2],
  "num_processes": 3
}
```

This will restrict training to GPUs 0, 1, and 2, launching 3 processes.

3. External tracking defaults to `report_to: "none"`. To use Weights & Biases, set `"report_to": "wandb"` in `config.json` or pass `--report_to=wandb`, then log in:

```bash
wandb login
```

Follow the instructions that are printed, to locate your API key and configure it.

Once that is done, any of your training sessions and validation data will be available on Weights & Biases.

> ℹ️ If you would like to disable Weights & Biases or Tensorboard reporting entirely, use `--report_to=none`


4. Launch training with simpletuner; logs will be written to `debug.log`

```bash
simpletuner train
```

> ⚠️ At this point, if you used `simpletuner configure`, you are done! If not - these commands will work, but further configuration is required. See [the tutorial](TUTORIAL.md) for more information.

### Run unit tests

To run unit tests to ensure that installation has completed successfully:

```bash
python -m unittest discover tests/
```

## Advanced: Multiple configuration environments

For users who train multiple models or need to quickly switch between different datasets or settings, two environment variables are inspected at startup.

To use them:

```bash
simpletuner train env=default config_backend=env
```

- `env` will default to `default`, which points to the typical `SimpleTuner/config/` directory that this guide helped you configure
  - Using `simpletuner train env=pixart` would use `SimpleTuner/config/pixart` directory to find `config.env`
- `config_backend` will default to `env`, which uses the typical `config.env` file this guide helped you configure
  - Supported options: `env`, `json`, `toml`, or `cmd` if you rely on running `train.py` manually
  - Using `simpletuner train config_backend=json` would search for `SimpleTuner/config/config.json` instead of `config.env`
  - Similarly, `config_backend=toml` will use `config.env`

You can create `config/config.env` that contains one or both of these values:

```bash
ENV=default
CONFIG_BACKEND=json
```

They will be remembered upon subsequent runs. Note that these can be added in addition to the multiGPU options described [above](#multiple-gpu-training).

## Training Data

A publicly-available dataset is available [on Hugging Face Hub](https://huggingface.co/datasets/bghira/pseudo-camera-10k) with approximately 10k images with captions as filenames, ready for use with SimpleTuner.

You can organize images in a single folder or neatly organize them into subdirectories.

### Image Selection Guidelines

**Quality Requirements:**
- No JPEG artifacts or blurry images - modern models will pick these up
- Avoid grainy CMOS sensor noise (will appear in all generated images)
- No watermarks, badges, or signatures (these will be learned)
- Movie frames generally don't work due to compression (use production stills instead)

**Technical Specifications:**
- Images optimally divisible by 64 (allows reuse without resizing)
- Mix square and non-square images for balanced capabilities
- Use varied, high-quality datasets for best results

### Captioning

Generate captions with [CaptionFlow](CAPTIONFLOW.md). The trainer accepts these caption sources.

- Filename as caption (default)
- Text files with `--caption_strategy=textfile`
- JSONL, CSV, or advanced metadata files

**Recommended captioning tools:**
- **InternVL2**: Best quality but slow (small datasets)
- **BLIP3**: Best lightweight option with good instruction following
- **Florence2**: Fastest but some dislike outputs

### Training Batch Size

Your maximum batch size depends on VRAM and resolution:
```
vram use = batch size * resolution + base_requirements
```

**Key principles:**
- Use highest batch size possible without VRAM issues
- Higher resolution = more VRAM = lower batch size
- If batch size 1 at 128x128 doesn't work, hardware is insufficient

#### Multi-GPU Dataset Requirements

When training with multiple GPUs, your dataset must be large enough for the **effective batch size**:
```
effective_batch_size = train_batch_size × num_gpus × gradient_accumulation_steps
```

**Example:** With 4 GPUs and `train_batch_size=4`, you need at least 16 samples per aspect bucket.

**Solutions for small datasets:**
- Use `--allow_dataset_oversubscription` to auto-adjust repeats
- Manually set `repeats` in your dataloader config
- Reduce batch size or GPU count

See [DATALOADER.md](DATALOADER.md#multi-gpu-training-and-dataset-sizing) for complete details.

## Publishing to Hugging Face Hub

To automatically push models to Hub upon completion, add to `config/config.json`:

```json
{
  "push_to_hub": true,
  "hub_model_name": "your-model-name"
}
```

Login before training:
```bash
huggingface-cli login
```

## Debugging

Enable detailed logging by adding to `config/config.env`:

```bash
export SIMPLETUNER_LOG_LEVEL=DEBUG
export SIMPLETUNER_TRAINING_LOOP_LOG_LEVEL=DEBUG
```

A `debug.log` file will be created in the project root with all log entries.
