# Local training metrics

SimpleTuner can record training metrics without an external tracking service. Set:

```json
{
  "report_to": "simpletuner"
}
```

Use comma-separated values such as `report_to=simpletuner,wandb` to enable the local tracker alongside an external tracker. The tracker is model-independent and receives the same scalar calls used by the other Accelerate trackers.

**Training Runs** also shows progress reported by active workers, including jobs using `report_to: none`. Select the worker job to chart the reported loss, learning rate, or throughput. The server keeps recent samples at five-second resolution when available and samples older progress more sparsely as the run grows. Saved samples remain available after a server restart. Offline reports, validation media, and timestep distributions remain available through the saved environment output.

## Merge environments

In **Environment → Model**, check two or more saved environments and choose **Merge**. Wait for queued and running jobs to finish first. Choose which name to keep. If you include `default`, it keeps its name. Each differing setting starts with the most recently modified environment’s value, including **Not set**. Choose another value or use **Edit**. Matching settings need no review.

**Merge** backs up the original configurations under `environment-merges/` in the WebUI state directory. Only the kept environment remains in the list. Dataloaders stay at their original paths. SimpleTuner combines local histories in the chosen `output_dir`, copies indexed validation media and rebuilds the report. Your worker runs appear under the kept environment and retain their job IDs.

Check **Save each environment as a version** to preview the creation order. In **Version history**, each original environment appears under its name and creation date, newest first. This includes the one you kept before applying the merged settings. You can compare or restore any version. Keep the local `environment-merges/` backups for these versions. Git and Git Mirror are optional. Existing Git commits also appear in the history.

To bring checkpoints together, select a saved `output_dir` and check **Move outputs and checkpoints here**. Otherwise, other files stay in place. Moves require separate local directories under the output root on the same filesystem. Duplicate names receive a suffix. Source metrics and validation media stay in place.

## Output contract

The training output directory contains:

| File | Purpose |
| --- | --- |
| `training_metrics.jsonl` | Append-only scalar records with step and UTC timestamp |
| `training_metrics.json` | Atomic run manifest, metric names, status, and selected configuration values |
| `validation_media.jsonl` | Indexed validation image, video, and audio paths |
| `timestep_distribution.jsonl` | Timestep samples grouped by global step when `log_timestep_distribution` is enabled |
| `training_report.html` | Self-contained report that opens without a server |

The JSONL files are the raw interface for analysis tools. A resumed run appends records instead of replacing them. Under DDP, only the main process writes these files.

The HTML report embeds a bounded copy of the scalar history and uses relative paths for validation media. Archive it with the output directory.

When a tracker does not collect system telemetry natively, SimpleTuner records numeric CPU, memory, disk, network, and GPU telemetry for that tracker. WandB is skipped for manual system telemetry because its client already reports host metrics.

## WebUI

Open **Metrics**, then **Training Runs**. Runs are discovered from saved WebUI environments. The page provides:

- dynamic scalar selection, up to eight series
- latest values over step or elapsed minutes
- timestep distribution over global step
- validation galleries grouped by prompt for each training step
- a link to the offline report

**Training timings** shows the latest recorded step time, average and rolling step rates, sample rate, and ETA where available. Step time, step rates and ETA exclude time spent generating validation samples and calculating validation loss. Each value shows its sampled step. Local runs use the SimpleTuner tracker. Multi-node runs report from rank 0, not from individual GPUs. The panel uses existing telemetry and does not enable a profiler.

After validation produces samples at two different training steps, **Median validation interval** shows the median elapsed time between successive sampling rounds. Each step counts once, regardless of how many prompts or outputs it has. The calculation starts fresh when training resumes.

For remote Webshart datasets with a source shard cache and a Webshart build supporting retrieval statistics, expand **Dataset runtime** below the timings. The rank-zero reporter shows session cache hits, misses and evictions, fill time by reason, and recent shards with their total downloads. A **carry over** reason comes from the aspect-bucket scheduler. A cache miss may be served by a range read without downloading the whole shard.

In **System**, use **Machine** to select the orchestrator or a worker you can view. Updated workers report GPU readings, CPU usage, and RAM usage with their heartbeats. The GPU chart history is scoped to that machine. The page labels stale readings and shows when a worker has yet to send a sample.

For Prometheus, enable the **Workers** category in **Metrics → System**. `/api/metrics/prometheus` exports the latest visible worker hardware and active training samples. Worker metrics use `worker_id`, with `gpu_index` for devices and `job_id` for training. Sample timestamp gauges show when data last arrived. Stale hardware readings are omitted.

## Validation image storage

PNG remains the default. For smaller archives, set:

```json
{
  "validation_image_format": "webp",
  "validation_image_quality": 90
}
```

`validation_image_quality` applies to WebP, JPEG, and JPEG XL. Audio and video keep their existing formats.

Set `validation_image_format` to `jxl` to save JPEG XL. Install the `simpletuner[jxl]` extra and view the gallery or report in a browser that decodes `image/jxl`.

## API

All endpoints require normal WebUI authentication:

```text
GET /api/metrics/training/runs
GET /api/metrics/training/jobs/{job_id}
GET /api/metrics/training/runs/{environment}?max_points=2000&metric=train_loss
GET /api/metrics/training/runs/{environment}/media/{path}
GET /api/metrics/training/runs/{environment}/report
```

The local run endpoints resolve output directories from configured environments. They accept configured environment names. Scalar reads can be bounded by `start_step`, `end_step`, `max_points`, and repeated `metric` parameters.
