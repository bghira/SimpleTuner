# Distributed Training (Multi-node)

This document contains notes* on configuring a 4-way 8xH100 cluster for use with SimpleTuner.

> *This guide does not contain full end-to-end installation instructions. Instead, these serve as considerations to take when following the [INSTALL](INSTALL.md) document or one of the [quickstart guides](QUICKSTART.md).

## Storage backend

Multi-node DDP can also save checkpoints on node-local disks. Rank 0 collects the rank-specific files and publishes the complete checkpoint in its `output_dir`. Before resuming with the same topology, copy that entire checkpoint directory into the `output_dir` on each node. Sharded checkpoints (FSDP and DeepSpeed) require shared storage.

When VAE latents are precomputed, every rank must be able to read every dataset’s `cache_dir_vae`. The default lives under `output_dir`. For a custom path, use shared storage such as NFS or a shared cache backend such as S3 configured through `image_embeds`. With `vae_cache_ondemand`, ranks encode the latents they need during training.

Precomputed text embeddings and conditioning image embeddings also need storage readable by every rank when those caches are enabled.


### Ubuntu NFS example

Just a basic storage example that will get you started.

#### On the 'master' node that will write the checkpoints

**1. Install NFS Server Packages**

```bash
sudo apt update
sudo apt install nfs-kernel-server
```

**2. Configure the NFS Export**

Edit the NFS exports file to share the directory:

```bash
sudo nano /etc/exports
```

Add the following line at the end of the file (replace `slave_ip` with the actual IP address of your slave machine):

```
~/simpletuner/output slave_ip(rw,sync,no_subtree_check)
```

*If you want to allow multiple slaves or an entire subnet, you can use:*

```
~/simpletuner/output subnet_ip/24(rw,sync,no_subtree_check)
```

**3. Export the Shared Directory**

```bash
sudo exportfs -a
```

**4. Restart the NFS Server**

```bash
sudo systemctl restart nfs-kernel-server
```

**5. Verify NFS Server Status**

```bash
sudo systemctl status nfs-kernel-server
```

---

#### On the slave nodes that send optimiser and other states

**1. Install NFS Client Packages**

```bash
sudo apt update
sudo apt install nfs-common
```

**2. Create the Mount Point Directory**

Ensure the directory exists (it should already exist based on your setup):

```bash
sudo mkdir -p ~/simpletuner/output
```

*Note:* If the directory contains data, back it up, as mounting will hide existing contents.

**3. Mount the NFS Share**

Mount the master's shared directory to the slave's local directory (replace `master_ip` with the master's IP address):

```bash
sudo mount master_ip:~/simpletuner/output ~/simpletuner/output
```

**4. Verify the Mount**

Check that the mount is successful:

```bash
mount | grep ~/simpletuner/output
```

**5. Test Write Access**

Create a test file to ensure you have write permissions:

```bash
touch ~/simpletuner/output/test_file_from_slave.txt
```

Then, check on the master machine if the file appears in `~/simpletuner/output`.

**6. Make the Mount Persistent**

To ensure the mount persists across reboots, add it to the `/etc/fstab` file:

```bash
sudo nano /etc/fstab
```

Add the following line at the end:

```
master_ip:~/simpletuner/output ~/simpletuner/output nfs defaults 0 0
```

---

#### **Additional Considerations:**

- **User Permissions:** Ensure that the `ubuntu` user has the same UID and GID on both machines so that file permissions are consistent. You can check UIDs with `id ubuntu`.

- **Firewall Settings:** If you have a firewall enabled, make sure to allow NFS traffic. On the master machine:

  ```bash
  sudo ufw allow from slave_ip to any port nfs
  ```

- **Synchronize Clocks:** It's good practice to have both systems' clocks synchronized, especially in distributed setups. Use `ntp` or `systemd-timesyncd`.

- **Testing DeepSpeed Checkpoints:** Run a small DeepSpeed job to confirm that checkpoints are correctly written to the master's directory.


## Dataloader configuration

Very-large datasets can be a challenge to efficiently manage. SimpleTuner will automatically shard datasets over each node and distribute pre-processing across every available GPU in the cluster, while using asynchronous queues and threads to maintain throughput.

### Dataset sizing for multi-GPU training

When training across multiple GPUs or nodes, your dataset must contain enough samples to satisfy the **effective batch size**:

```
effective_batch_size = train_batch_size × num_gpus × gradient_accumulation_steps
```

**Example calculations:**

| Configuration | Calculation | Effective Batch Size |
|--------------|-------------|---------------------|
| 1 node, 8 GPUs, batch_size=4, grad_accum=1 | 4 × 8 × 1 | 32 samples |
| 2 nodes, 16 GPUs, batch_size=8, grad_accum=2 | 8 × 16 × 2 | 256 samples |
| 4 nodes, 32 GPUs, batch_size=8, grad_accum=1 | 8 × 32 × 1 | 256 samples |

Each aspect ratio bucket in your dataset must contain at least this many samples (accounting for `repeats`) or training will fail with a detailed error message.

#### Solutions for small datasets

If your dataset is smaller than the effective batch size:

1. **Reduce batch size** - Lower `train_batch_size` to reduce memory requirements
2. **Reduce GPU count** - Train on fewer GPUs (though this slows training)
3. **Increase repeats** - Set `repeats` in your [dataloader configuration](DATALOADER.md#repeats)
4. **Enable automatic oversubscription** - Use `--allow_dataset_oversubscription` to automatically adjust repeats

The `--allow_dataset_oversubscription` flag (documented in [OPTIONS.md](OPTIONS.md#--allow_dataset_oversubscription)) will automatically calculate and apply the minimum required repeats for your configuration, making it ideal for prototyping or small dataset experiments.

Audio-only training also partitions each duration bucket across data-parallel ranks. Context-parallel ranks within one replica share its slice. When VAE preparation removes samples from a training index, the ranks repartition the saved membership before sampling.

For an indexed Webshart Parquet capture with native sampling, each rank opens a prepared membership view and reads batches of references. Geometry for supported image crops is cached by shard on disk. Keep this cache on storage available to the ranks that open it. Keep the source objects and manifest stable. A checkpoint resumes with the same dataset rules, seed, sampling policy, world size, batch sizes, and accumulation settings. Prefetch buffers batches, and the checkpoint records which batches training consumed.

With sequential `shard_local`, data-parallel ranks visit the same shard windows and each rank takes its slice of the batch. The native sampler carries unfinished aspect buckets into the next window. Resume reopens the saved window at the last consumed batch.

### Slow image scan / discovery

The **discovery** backend currently restricts aspect bucket data collection to a single node. This can take an **extremely** long time with very-large datasets as each image has to be read from storage to retrieve its geometry.

To work-around this problem, the [parquet metadata_backend](DATALOADER.md#parquet-caption-strategy-json-lines-datasets) should be used, allowing you to preprocess your data in any manner accessible to you. As outlined in the linked document section, the parquet table contains the `filename`, `width`, `height`, and `caption` columns to help quickly and efficiently sort the data into its respective buckets.


### Webshart cache and startup tuning { #webshart-cache-and-startup }

Keep a fast, persistent cache on each worker's local SSD or NVMe. Put the Webshart catalogue, caption metadata, and geometry cache there along with downloaded shards. Point all ranks on a host at the same directory for each dataset when they can reuse the same physical shards. Keep checkpoints on the shared storage used by your distributed job. The H200 run used sequential shared windows for DataComp and disjoint shard ownership for selected datasets. The single-host L40S run used shared sequential windows for most datasets, including its paired editing data.

#### Load an indexed dataset on demand

Install the same Webshart build on every worker. Start with an index that already has image dimensions and captions. For TAR, point `source` at the image shards and `metadata` at their matching Webshart index. For Parquet with embedded images, use `"format": "parquet"` and point `source` at the Hub dataset or S3 prefix. Supply `webshart.manifest` when the capture has a separate manifest, and map `webshart.columns` if the column names differ. Configure credentials on each worker, for example with `HF_TOKEN` for gated Hub sources or `AWS_PROFILE` for an S3 endpoint. See the [dataloader reference](DATALOADER.md#webshart-datasets) for source options.

Set `WEBSHART_CACHE_ROOT` in each worker's environment to its local cache mount, for example `/mnt/nvme/webshart`. This example `multidatabackend.json` uses a Hub TAR with separately indexed metadata. Replace the repo IDs and size the cache for your shards. Set `webshart.caption_key` if you need a particular indexed field, such as `json_label` for structured prompts.

```json
[
  {
    "id": "training-images",
    "type": "webshart",
    "dataset_type": "image",
    "source": "your-org/image-shards",
    "metadata": "your-org/image-shard-index",
    "metadata_backend": "webshart",
    "caption_strategy": "webshart",
    "resolution": 512,
    "resolution_type": "pixel_area",
    "crop": false,
    "vae_cache_disable": true,
    "text_embeds": "online-text",
    "webshart": {
      "format": "tar",
      "cache_dir": "{env:WEBSHART_CACHE_ROOT}/training-images",
      "sampling_policy": "shard_local",
      "sampling_order": "sequential",
      "shard_cache_gb": 128,
      "parallel_downloads": 4
    }
  },
  {
    "id": "online-text",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "{env:WEBSHART_CACHE_ROOT}/online-text",
    "text_cache_encode_only": true
  }
]
```

In the trainer config, use a positive `max_train_steps` and `data_backend_sampling: "uniform"` to allow a cold, eligible image dataset to prepare one shard window at a time. The text backend above encodes only scheduled batches. `vae_cache_disable` does the same for VAE encoding on latent models. Pixel-space models already work on pixels. Online encoding saves startup work and artifact storage at the cost of compute and memory during training.

Look for `Preparing Webshart geometry as training opens shard windows` in the startup log. The trainer still opens the catalogue and reads metadata for the windows it visits. Options that require a complete view, such as automatic dataset weighting, dataset-based validation, or some paired datasets, use indexed preparation. A compatible prepared index can be reused. Leave aspect discovery enabled for a cold start. Keep the source snapshot, sampling settings, rank layout and batch sizes stable when resuming. Leave `max_num_samples` unset for windowed preparation. For validation without a full dataset view, use `validation_prompt_library` in place of `validation_using_datasets`. Strict epochs can stream when the catalogue supplies a physical row count. See the [windowed sampling rules](DATALOADER.md#webshart-datasets).

#### Size the disk cache and read-ahead separately

1. **Estimate demand per host.** Read compressed shard sizes from the manifest or the source object listing. With `shard_local` and sequential order, ranks read slices of the same shard windows. With `rank_shard_local`, count the union of shards owned by the host's data ranks. This policy requires at least one shard per data rank. Start with a shared directory on each host. If you use `{global_rank}` or independent per-rank shard orders, budget each resulting cache separately and account for repeated downloads.
2. **Size for reuse.** If the assigned inventory fits, keep it warm. H200 Photo Aesthetics used 87–95 GiB per host, so we raised the budget from 48 to 96 GiB. If the dataset is larger, size for the distinct shards needed across the active window, any carried aspect buckets, and the next window. Translate the byte sum into GiB by dividing by `1024^3`. Add up the limits of all distinct cache directories on the node. Reserve extra disk for locked shards, temporary downloads, the catalogue and geometry, any repacked Parquet copies, and checkpoints if they share the device.
3. **Set the read-ahead budget.** `SIMPLETUNER_WEBSHART_PREFILL_GIB` sets a speculative prefetch limit for each Webshart dataset in that worker's environment, independently of `webshart.shard_cache_gb`. An active window that fits can still be prefetched with a budget of `0`. On the L40S, the three largest DALL·E TARs totaled about 28.2 GiB. A 29 GiB read-ahead allowance covered the active, carried, and upcoming shards within a 128 GiB disk cache. Treat these as measured examples. Tune `parallel_downloads` or the background-only `SIMPLETUNER_WEBSHART_PREFILL_DOWNLOADS` until the next shards finish before they are needed. More concurrent downloads can compete with active reads and take more temporary disk space. The byte limit requires a Webshart build that supports `sequential_prefill(max_bytes=...)`.
4. **Compare cold and warm reads.** Check per-dataset cache growth or eviction, remote bytes transferred, and the slowest rank's batch time. Use `SIMPLETUNER_LOG_LEVEL=DEBUG` for shard counts, foreground lease waits, and image read timings. Disk cache growth alone omits direct range traffic. If warm runs still refetch the same shards, reduce batch fan-out or speculative prefetch before raising disk limits. On both runs, switching LAION alone to 512 px square center crops reduced the observed batches to one shard apiece. Use that trade-off only where losing the original framing is acceptable.

Whole-shard caching reduces repeated remote reads when batches reuse those shards. It costs a full download on a cold miss and uses local disk. Set `shard_cache_gb: 0` for indexed range reads where reuse is low or shards are too large. Sparse Parquet batches can benefit from range reads even when the whole-shard cache is enabled. To resize one cache for a resumed run, set `SIMPLETUNER_WEBSHART_SHARD_CACHE_GIB='{"training-images": 96}'` in the worker environment, using the actual dataset ID. This changes the disk budget while preserving the sampler checkpoint. Changes to crops or sampling policy change the dataset layout and should be tested in a fresh run.

### Storage space

Huge datasets, especially when using the T5-XXL text encoder, will consume enormous quantities of space for the original data, the image embeds, and the text embeds.

#### Cloud storage

Using a provider such as Cloudflare R2, one can generate extremely large datasets with very little storage fees.

See the [dataloader configuration guide](DATALOADER.md#local-cache-with-cloud-dataset) for an example of how to configure the `aws` type in `multidatabackend.json`

- Image data can be stored locally or via S3
  - If images are in S3, the preprocessing speed reduces according to network bandwidth
  - If images are stored locally, this does not take advantage of NVMe throughput during **training**
- Image embeds and text embeds can be separately stored on local or cloud storage
  - Placing embeds on cloud storage reduce the training rate very little, as they are fetched in parallel

Ideally, all images and all embeds are simply maintained in a cloud storage bucket. This greatly simplifies the risk of issues during pre-processing and resuming training.

#### On-demand VAE encoding

For large datasets where storing cached VAE latents is impractical due to storage constraints or slow shared storage access, you can use `--vae_cache_disable`. This disables the VAE cache entirely, forcing the VAE to encode images on-the-fly during training.

This increases GPU computation load but significantly reduces storage requirements and network I/O for cached latents.

#### Preserving filesystem scan caches

If your datasets so large that scanning for new images becomes a bottleneck, adding `preserve_data_backend_cache=true` to each dataloader config entry will prevent the backend from being scanned for new images.

**Note** that you should then use the `image_embeds` data backend type ([more information here](DATALOADER.md#local-cache-with-cloud-dataset)) to allow these cache lists to live separately in case your pre-processing job is interrupted. This will prevent the **image list** from being re-scanned at startup.

#### Data compression

Data compression should be enabled by adding the following to `config.json`:

```json
{
    ...
    "--compress_disk_cache": true,
    ...
}
```

This will use inline gzip to reduce the amount of redundant disk space consumed by the rather-large text and image embeds.

## Configuring via 🤗 Accelerate

When using `accelerate config` (`~/.cache/huggingface/accelerate/default_config.yaml`) to deploy SimpleTuner, these options will take priority over the contents of `config/config.env`

An example default_config for Accelerate that does not include DeepSpeed:

```yaml
# this should be updated on EACH node.
machine_rank: 0
# Everything below here is the same on EACH node.
compute_environment: LOCAL_MACHINE
debug: false
distributed_type: MULTI_GPU
downcast_bf16: 'no'
dynamo_config:
  dynamo_backend: NO
enable_cpu_affinity: false
main_process_ip: 10.0.0.100
main_process_port: 8080
main_training_function: main
mixed_precision: bf16
num_machines: 4
num_processes: 32
rdzv_backend: static
same_network: false
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
```

### DeepSpeed

This document doesn't go into as much detail as the [dedicated page](DEEPSPEED.md).

When optimising training on DeepSpeed for multi-node, using the lowest-possible ZeRO level is **essential**.

For example, an 80G NVIDIA GPU can successfully train Flux with ZeRO level 1 offload, minimising overhead substantially.

Adding the following lines

```yaml
# Update this from MULTI_GPU to DEEPSPEED
distributed_type: DEEPSPEED
deepspeed_config:
  deepspeed_multinode_launcher: standard
  gradient_accumulation_steps: 1
  gradient_clipping: 0.01
  zero3_init_flag: false
  zero_stage: 1
```

### torch compile optimisation

For extra performance (with a drawback of compatibility issues) you can enable torch compile by adding the following lines into each node's yaml config:

```yaml
dynamo_config:
  # Update this from NO to INDUCTOR
  dynamo_backend: INDUCTOR
  dynamo_mode: max-autotune
  dynamo_use_dynamic: false
  dynamo_use_fullgraph: false
```

## Expected performance

- 4x H100 SXM5 nodes connected via local network
- 1TB of memory per node
- Training cache streaming from shared S3-compatible data backend (Cloudflare R2) in same region
- Batch size of **8** per accelerator, and **no** gradient accumulation steps
  - Total effective batch size is **256**
- Resolution is at 1024px with data bucketing enabled
- **Speed**: 15 seconds per step with 1024x1024 data when full-rank training Flux.1-dev (12B)

Lower batch sizes, lower resolution, and enabling torch compile can bring the speed into **iterations per second**:

- Reduce resolution to 512px and disable data bucketing (square crops only)
- Swap DeepSpeed from AdamW to Lion fused optimiser
- Enable torch compile with max-autotune
- **Speed**: 2 iterations per second

## GPU Health Monitoring

SimpleTuner includes automatic GPU health monitoring to detect hardware faults early, which is especially important in distributed training where a single GPU failure can waste compute time and money across the entire cluster.

### GPU Circuit Breaker

The **GPU circuit breaker** is always enabled and monitors:

- **ECC errors** - Detects uncorrectable memory errors (important for A100/H100 GPUs)
- **Temperature** - Alerts when approaching thermal shutdown threshold
- **Throttling** - Detects hardware slowdown from thermal or power issues
- **CUDA errors** - Catches runtime errors during training

When a GPU fault is detected:

1. A `gpu.fault` webhook is emitted (if webhooks are configured)
2. The circuit opens to prevent further training on faulty hardware
3. Training exits cleanly so orchestrators can terminate the instance

### Webhook Configuration

Configure webhooks in your `config.json` to receive GPU fault alerts:

```json
{
  "--webhook_config": "config/webhooks.json"
}
```

Example `webhooks.json` for Discord alerts:

```json
{
  "webhook_url": "https://discord.com/api/webhooks/...",
  "webhook_type": "discord"
}
```

Or for raw HTTP webhooks to an orchestrator:

```json
{
  "webhook_url": "https://your-orchestrator.com/webhook",
  "webhook_type": "raw"
}
```

The orchestrator will receive a `gpu.fault` event with full GPU metrics, allowing automatic instance termination or failover.

### Multi-Node Considerations

In multi-node training:

- Each node runs its own GPU health monitor
- A GPU fault on any node will trigger a webhook from that node
- The training job will fail on all nodes due to distributed communication failure
- Orchestrators should monitor for faults from any node in the cluster

See [Resilience Infrastructure](experimental/cloud/RESILIENCE.md#gpu-circuit-breaker) for detailed webhook payload format and programmatic access.

## Distributed training caveats

- Every node must have the same number of accelerators available
- Only LoRA/LyCORIS can be quantised, so full distributed model training requires DeepSpeed instead
- This is a very high-cost operation, and high batch sizes might slow you down more than you want, requiring scaling up the count of GPUs in the cluster. A careful balance of budgeting should be considered.
- (DeepSpeed) Validations might need to be disabled when training with DeepSpeed ZeRO 3
- (DeepSpeed) Model saving ends up creating weird sharded copies when saving with ZeRO level 3, but levels 1 and 2 function as expected
- (DeepSpeed) The use of DeepSpeed's CPU-based optimisers becomes required as it handles sharding and offload of the optim states.
