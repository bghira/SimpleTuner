# Scheduled Sampling (Rollout)

## Background

Standard diffusion training relies on "Teacher Forcing". We take a clean image, add a precise amount of noise to it, and ask the model to predict that noise (or the velocity/original image). The input to the model is always "perfectly" noisy—it lies exactly on the theoretical noise schedule.

However, during inference (generation), the model feeds on its own outputs. If it makes a small error at step $t$, that error feeds into step $t-1$. These errors accumulate, causing the generation to drift off the manifold of valid images. This discrepancy between training (perfect inputs) and inference (imperfect inputs) is called **Exposure Bias**.

**Scheduled Sampling** (often called "Rollout" in this context) addresses this by training the model on its own generated outputs.

## How it works

Instead of simply adding noise to a clean image, the training loop occasionally performs a mini-inference session:

1.  Pick a **target timestep** $t$ (the step we want to train on).
2.  Pick a **source timestep** $t+k$ (a noisier step further back in the schedule).
3.  Use the model's *current* weights to actually generate (denoise) from $t+k$ down to $t$.
4.  Use this self-generated, slightly imperfect latent at step $t$ as the input for the training pass.

By doing this, the model sees inputs that contain the exact kind of artifacts and errors it currently produces. It learns to say, "Ah, I made this mistake, here is how I correct it," effectively pulling the generation back onto the valid path.

## Configuration

This feature is experimental and adds computational overhead, but it can significantly improve prompt adherence and structural stability, especially on small datasets (Dreambooth).

To enable it, you must configure a non-zero `max_step_offset`.

### Basic Setup

Add the following to your `config.json`:

```json
{
  "scheduled_sampling_max_step_offset": 10,
  "scheduled_sampling_probability": 1.0,
  "scheduled_sampling_sampler": "unipc"
}
```

### Options Reference

#### `scheduled_sampling_max_step_offset` (Integer)
**Default:** `0` (Disabled)
Each selected example draws between 1 and `scheduled_sampling_max_step_offset` rollout steps. The noise boundary can shorten the rollout.

#### `scheduled_sampling_step_stride`

Positive integer, default `1`. Sets the number of training ticks per rollout step independently of validation. With 1,000 flow ticks, a stride of 32 and a maximum offset of 1 move from noise fraction 0.512 to 0.480 in one forward. Discrete diffusion uses scheduler indices. The first step is shortened if the source would exceed the noise limit.

#### `scheduled_sampling_probability` (Float)
**Default:** `0.0`
The chance (0.0 to 1.0) that any given batch item will undergo rollout.
*   `1.0`: Every sample is rolled out (heaviest compute).
*   `0.5`: 50% of samples are standard training, 50% are rollout.

#### `scheduled_sampling_ramp_steps` (Integer)
**Default:** `0`
If set, the probability will linearly ramp from `scheduled_sampling_prob_start` (default 0.0) to `scheduled_sampling_prob_end` (default 0.5) over this many global steps.
> 🟢 **Tip:** This acts as a "warmup". It lets the model learn basic denoising first before introducing the harder task of fixing its own errors.

#### `scheduled_sampling_sampler` (String)
**Default:** `unipc`
DDPM uses the selected solver. Flow and EDM use Euler in noise fraction.
*   **Choices:** `unipc` (recommended, fast & accurate), `euler`, `dpm`.

### ReflexFlow

ReflexFlow applies only to rolled examples. Flow models enable it by default. For epsilon, v or clean-sample prediction, set `scheduled_sampling_reflexflow=true` to opt in.

*   `scheduled_sampling_reflexflow_alpha`: Scale the exposure-bias-based loss weight (frequency compensation).
*   `scheduled_sampling_reflexflow_beta1`: Scale the directional anti-drift regularizer (default 10.0 to mirror the paper).
*   `scheduled_sampling_reflexflow_beta2`: Scale the frequency-compensated loss (default 1.0).

SimpleTuner converts predictions to noise-ward velocities for directional alignment. It weights the native training loss on the rolled state by the square of 1 plus alpha times the normalized absolute velocity difference. The clean reference is detached. This adapts the [ReflexFlow objective](https://arxiv.org/abs/2512.04904) to one gradient pass.

### Performance Impact

Each depth runs one full batch, including finished rows. The deepest rollout across ranks sets the cost. Frequency compensation adds one reference forward when alpha is nonzero. With no active rows across ranks there are no extra forwards.

HDiT+ can combine scheduled sampling with XM noise candidates. Each image draws one depth shared by its candidates. The final exit selects the winning noise draw after ReflexFlow weighting. Earlier exits train on that same draw with their native loss. Two candidates double the rollout batch size.
