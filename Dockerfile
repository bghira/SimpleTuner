# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d AS uv
FROM nvidia/cuda:13.2.1-devel-ubuntu24.04@sha256:44a9504c6dfb50b1241464241b02a93871928f373de6f5a644cf5fe9f080aa63

LABEL org.opencontainers.image.source="https://github.com/bghira/SimpleTuner" \
      org.opencontainers.image.description="SimpleTuner training server and GPU worker" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later"

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    CUDA_HOME=/usr/local/cuda \
    HF_HOME=/workspace/huggingface \
    SIMPLETUNER_WORKSPACE=/workspace/simpletuner \
    PYTHONUNBUFFERED=1

# Keep nvcc and the host compiler available for extensions built on the rented GPU.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl ffmpeg git git-lfs libsm6 libsndfile1 libxext6 \
        openssh-server python3.12 python3.12-dev python3.12-venv rsync tini \
    && rm -rf /var/lib/apt/lists/* \
    && rm -f /etc/ssh/ssh_host_*_key /etc/ssh/ssh_host_*_key.pub \
    && git lfs install --system

WORKDIR /build/simpletuner
# PyTorch wheels supply matching cuDNN/NCCL. Do not put the CUDA driver stubs on the runtime library path.
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=bind,target=/build/simpletuner,rw \
    --mount=type=cache,target=/root/.cache/uv,sharing=locked \
    uv venv --seed --python /usr/bin/python3.12 "$VIRTUAL_ENV" \
    && uv pip install --link-mode=copy --torch-backend=cu132 \
        '.[cuda,jxl]' 'torchcodec==0.17.0+cu132' 'sageattention==1.0.6' \
    && uv pip check

COPY --chmod=755 docker-start.sh /usr/local/bin/simpletuner-container
WORKDIR /workspace/simpletuner
EXPOSE 22 8001
ENTRYPOINT ["/usr/bin/tini", "-g", "--", "/opt/nvidia/nvidia_entrypoint.sh", "/usr/local/bin/simpletuner-container"]
CMD ["simpletuner", "server", "--host", "0.0.0.0", "--port", "8001"]
