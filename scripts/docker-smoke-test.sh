#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )) || [[ ${2:-} != '' && ${2:-} != --gpu ]]; then
    echo "Usage: $0 IMAGE [--gpu]" >&2
    exit 2
fi

image="$1"
options=(--platform linux/amd64)
if [[ ${2:-} == --gpu ]]; then
    options+=(--gpus all -e VERIFY_GPU=1)
fi

docker run --rm "${options[@]}" -e SIMPLETUNER_DISABLE_SSH=1 -e SSH_PUBLIC_KEY=test "$image" bash -ec '
    test ! -e "$HOME/.ssh/authorized_keys"
    test ! -e /etc/ssh/ssh_host_ed25519_key
    test ! -e /run/sshd.pid
    exec simpletuner worker --help
' >/dev/null
docker run --rm -i "${options[@]}" -e IMAGE_VARIANT="${IMAGE_VARIANT:-standard}" "$image" bash -eu <<'SH'
cd /tmp
echo '__global__ void probe() {} int main() { probe<<<1,1>>>(); return 0; }' > probe.cu
nvcc -arch=sm_89 -cudart shared probe.cu -o l40s
nvcc -arch=sm_90 probe.cu -o h100
if [[ "$IMAGE_VARIANT" == devel ]]; then
    for tool in nsys ncu cuda-gdb compute-sanitizer; do
        "$tool" --version
    done
fi
SH
docker run --rm -i "${options[@]}" "$image" python - <<'PY'
import os
from importlib.resources import files

import torch
import torchaudio
import torchcodec
import torchvision

assert torch.version.cuda == "13.2", torch.__version__
for module in (torch, torchvision, torchaudio, torchcodec):
    assert module.__version__.endswith("+cu132"), (module.__name__, module.__version__)

package = files("simpletuner")
assert package.joinpath("templates/cloud_tab.html").is_file()
assert any(
    example.name.startswith("multidatabackend")
    for example in package.joinpath("examples/_shared").iterdir()
)

if os.environ.get("VERIFY_GPU") == "1":
    import bitsandbytes  # noqa: F401

    assert torch.cuda.is_available(), "No CUDA GPU is visible."
    assert torch.distributed.is_nccl_available(), "NCCL support is missing."
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    value = torch.eye(16, device="cuda", dtype=dtype)
    assert (value @ value).float().trace().item() == 16
    print(torch.cuda.get_device_name())
PY

container="$(docker run -d "${options[@]}" "$image")"
trap 'docker rm -f "$container" >/dev/null' EXIT
for (( attempt = 0; attempt < 90; attempt++ )); do
    if docker exec "$container" curl --fail --silent --max-time 2 http://127.0.0.1:8001/api/auth/setup/status; then
        printf '\n'
        docker exec "$container" ssh-keyscan -T 5 -t ed25519 127.0.0.1 >/dev/null
        exit 0
    fi
    if [[ $(docker inspect --format '{{.State.Running}}' "$container") != true ]]; then
        break
    fi
    sleep 1
done
docker logs "$container" >&2
exit 1
