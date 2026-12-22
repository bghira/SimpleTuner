# Docker for SimpleTuner

This Docker configuration provides a comprehensive environment for running the SimpleTuner application on various platforms including Runpod, Vast.ai, and other Docker-compatible hosts. It is optimized for ease of use and robustness, integrating tools and libraries essential for machine learning projects.

## Pull and run the published image

The following commands download the CUDA 13.2 image and start the WebUI on a Linux x86-64 host with NVIDIA GPU support in Docker.

```bash
docker pull ghcr.io/bghira/simpletuner:5.2.0-cu132-vast.1
docker run --gpus all -p 127.0.0.1:8001:8001 ghcr.io/bghira/simpletuner:5.2.0-cu132-vast.1
```

Open [the WebUI](http://localhost:8001) on the Docker host. For other published tags, see [GitHub Container Registry](https://ghcr.io/bghira/simpletuner).

Select **Development** when registering a Vast.ai worker or under **GPU Workers → Configure Worker → Storage → Image profile**. Check the version before confirming. Rebuilding an existing container erases files outside attached volumes. If the instance is gone, the choice applies to its next rental.

`ghcr.io/bghira/simpletuner-devel:5.2.0-cu132-vast.1` — Both repositories serve the same full image for this first tag. Subsequent releases use a smaller standard image.

## Container Features

- Standard keeps the CUDA compiler for training extensions. Development adds Nsight Systems, Nsight Compute, CUDA-GDB and Compute Sanitizer.
- Git, Git LFS, FFmpeg, SSH, and the compiler needed for CUDA extensions.
- Python 3.12 and the same CUDA 13.2 PyTorch dependencies as the project's CUDA extra. The build installs the current checkout.
- Hugging Face and W&B credentials are read from environment variables at runtime.

## Getting Started

### Windows OS support via WSL (Experimental)

The following guide was tested in a WSL2 Distro that has Dockerengine installed.


### 1. Building the Container

Clone the repository and navigate to the directory containing the Dockerfile. Build the Docker image using:

```bash
docker build --platform linux/amd64 -t simpletuner .
docker build --platform linux/amd64 --build-arg IMAGE_VARIANT=devel -t simpletuner-devel .
```

### 2. Running the Container

To run the container with GPU support, execute:

```bash
docker run --gpus all -it -p 127.0.0.1:8001:8001 simpletuner
```

The WebUI is available at `http://localhost:8001` on the Docker host. For SSH, map the container’s port 22 to a local port and supply a public key.

### 3. Environment Variables

To facilitate integration with external tools, the container supports environment variables for Huggingface and WandB tokens. Pass these at runtime as follows:

```bash
docker run --gpus all -e HF_TOKEN='your_token' -e WANDB_API_KEY='your_token' -it -p 127.0.0.1:8001:8001 simpletuner
```

### 4. Data Volumes

For persistent storage and data sharing between the host and the container, mount a data volume:

```bash
docker run --gpus all -v /path/on/host:/workspace -it -p 127.0.0.1:8001:8001 simpletuner
```

### 5. SSH Access

The image built above starts `sshd` for any command. It runs `ssh-keygen -A` to create missing host keys so each container has its own identity. Set `SIMPLETUNER_DISABLE_SSH=1` to skip SSH setup. SimpleTuner sets this automatically when deploying Vast.ai workers.

Login requires a public key. Supply `SSH_PUBLIC_KEY` (Vast.ai) or `PUBLIC_KEY` (Runpod), or mount `~/.ssh/authorized_keys` in the container. With neither variable set, you can add keys after startup. Password login is disabled. The published `5.2.0-cu132-vast.1` tag starts SSH only for `simpletuner server` with a key variable set.

On Vast.ai, choose [Entrypoint mode](https://docs.vast.ai/guides/instances/docker-environment#launch-modes) (`args`) to use these settings. SSH and Jupyter modes replace the entrypoint. If Vast reports `no hostkeys available`, add the following to **On-start Script** to generate the keys and retry SSH startup.

```bash
mkdir -p /etc/ssh /run/sshd && ssh-keygen -A && service ssh start
```

### 6. Using SimpleTuner

SimpleTuner is pre-installed and ready to use. You can run training commands directly:

```bash
simpletuner configure
simpletuner train
```

For configuration and setup, refer to the [installation documentation](INSTALL.md) and [quickstart guides](QUICKSTART.md).

### Run the image as a GPU worker

This example disables SSH and runs the worker in the foreground without the WebUI. Supply the orchestrator URL and worker credential. The worker only needs outbound access to the orchestrator.

```bash
docker run --rm --gpus all --shm-size=16g \
  -e SIMPLETUNER_DISABLE_SSH=1 \
  -e SIMPLETUNER_ORCHESTRATOR_URL \
  -e SIMPLETUNER_WORKER_TOKEN \
  simpletuner simpletuner worker
```

To connect the containerized worker through a Cloudflare Durable Objects relay instead of direct HTTP/SSE (no orchestrator tunnel required), set `SIMPLETUNER_WORKER_TRANSPORT=cloudflare`, `SIMPLETUNER_CF_RELAY_URL`, and `SIMPLETUNER_CF_RELAY_TOKEN` alongside `SIMPLETUNER_WORKER_TOKEN`. See [Cloudflare Integration](experimental/cloud/CLOUDFLARE.md).

On Vast.ai, use Entrypoint launch mode with `simpletuner worker` as the container command. The SSH and Jupyter launch modes replace the image's entrypoint. On Runpod, use the same command in the Pod template.

To rent storage for a specific machine, open **GPU Workers → Configure Worker → Storage**. Vast.ai starts billing when you confirm. For a managed worker, SimpleTuner saves the new volume for the next replacement rental on that machine. You can also select an existing detached volume. Restarting the instance or rebuilding its container keeps the current mounts. Clearing the selection leaves the volume billable. Delete unused volumes under **Vast.ai → Volumes**.

In the WebUI, open **Vast.ai → Volumes**, find GPUs on the volume’s machine, then enable **Store dataset copies and training caches on this volume** when deploying a worker. This uses the 5.2.0 image. At launch, choose **Copy from this server** to transfer local files. The worker uses the `simpletuner-data` folder under `/workspace` for approved copies and for default and relative local cache paths in managed datasets. Absolute paths, remote stores and output settings stay unchanged. Copies expire when the worker runs cleanup. Caches survive instance deletion. Check space on both disks. Vast bills the volume separately until you delete it.

Use an NVIDIA host with a driver that supports CUDA 13.2. Test the image on the target GPU before reusing it as a provider default.

## Additional Configuration

### Custom Scripts and Configurations

If you want to add custom startup scripts or modify configurations, extend the entry script (`docker-start.sh`) to fit your specific needs.

If any capabilities cannot be achieved through this setup, please open a new issue.

### Docker Compose

The repository’s `docker-compose.yml` starts the WebUI on port 8001 and maps host port 2222 to SSH. It mounts `./config`, `./datasets`, and `./output` under `/workspace/simpletuner`. Run these commands from the repository root.

```bash
docker compose up -d
docker compose exec simpletuner /bin/bash
```

> ⚠️ Please be cautious of handling your WandB and Hugging Face tokens! It's advised not to commit them even to a private version-control repository to ensure they are not leaked. For production use-cases, key management storage is recommended, but out of scope for this guide.
---

## Troubleshooting

### CUDA Version Mismatch

**Symptom**: The application fails to utilize the GPU, or errors related to CUDA libraries appear when attempting to run GPU-accelerated tasks.

**Cause**: This issue may occur if the CUDA version installed within the Docker container does not match the CUDA driver version available on the host machine.

**Solution**:
1. **Check CUDA Driver Version on Host**: Determine the version of the CUDA driver installed on the host machine by running:
   ```bash
   nvidia-smi
   ```
   This command will display the CUDA version at the top right of the output.

2. **Match Container CUDA Version**: Ensure that the version of the CUDA toolkit in your Docker image is compatible with the host's CUDA driver. NVIDIA generally allows forward compatibility but check the specific compatibility matrix on the NVIDIA website.

### SSH Connection Issues

**Symptom**: Unable to connect to the container via SSH.

**Cause**: Misconfiguration of SSH keys or the SSH service not starting correctly.

**Solution**:
1. **Check SSH Configuration**: Ensure that the public SSH key is correctly added to `~/.ssh/authorized_keys` in the container. Also, verify that the SSH service is up and running by entering the container and executing:
   ```bash
   service ssh status
   ```
2. To connect locally, publish container port 22 on the Docker host’s loopback interface. Then run `ssh -p 2222 root@127.0.0.1` in another terminal.
   ```bash
   docker run --gpus all -it -p 127.0.0.1:2222:22 -e SSH_PUBLIC_KEY="$(cat ~/.ssh/id_ed25519.pub)" simpletuner
   ```

### General Advice

- **Logs and Output**: Review the container logs and output for any error messages or warnings that can provide more context on the issue.
- **Documentation and Forums**: Consult the Docker and NVIDIA CUDA documentation for more detailed troubleshooting advice. Community forums and issue trackers related to the specific software or dependencies you are using can also be valuable resources.
