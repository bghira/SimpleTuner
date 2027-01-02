# HDiT+ quickstart

HDiT+ is an open-source research implementation of a text-conditioned, pixel-space image generator. It builds on the **Hourglass Diffusion Transformer** introduced by Katherine Crowson, Stefan Andreas Baumann, Alex Birch, Tanishq Mathew Abraham, Daniel Z. Kaplan, and Enrico Shippole. Their hourglass processes fine spatial detail with neighborhood attention, merges tokens for global attention at lower resolution, then expands them again through a decoder with a skip connection. Their experiments included class-conditioned ImageNet and unconditional FFHQ. [HDiT paper](https://proceedings.mlr.press/v235/crowson24a.html) · [Original implementation](https://github.com/crowsonkb/k-diffusion)

We wanted an openly inspectable route to training a prompt-conditioned model from scratch on a research budget. We started with low-resolution experiments, advanced the main text-to-image run from 256 px to 512 px, and scaled the 512 px stage to four 8-GPU H200 hosts. A separate 8× L40S run explored image editing and conditioning. The hourglass, neighborhood kernels, regional compilation, and local Webshart caches help make this scale practical. [512 px text-to-image checkpoint](https://huggingface.co/SimpleTuner/hdit-plus-512px) · [512 px edit checkpoint](https://huggingface.co/SimpleTuner/hdit-plus-512px-edit)

## Model and training

- **RGB flow matching.** The denoiser consumes noisy RGB patches and predicts clean RGB. Training converts that prediction to velocity for the flow-matching loss. Skrample’s Euler sampler takes the guided clean RGB prediction directly on the shifted noise schedule. The model operates directly on pixels throughout training and inference. Fine stages use 4×4 patches with neighborhood attention. A 2×2 merge reduces the bottleneck token count fourfold. Images must have height and width divisible by 8.
- **Dual text conditioning.** Frozen SigLIP 2 So400m Long and UMT5 Base provide up to 256 and 512 tokens, respectively. The current layouts project their masked penultimate features separately, concatenate the token streams, and cross-attend to them at every block. Structured JSON captions supply `high_level_description` to SigLIP and a JSON object that fits the 512-token limit to UMT5. Training can drop a stream. The `256px` flavour uses whole-caption dropout for classifier-free guidance. [SigLIP Long](https://huggingface.co/fancyfeast/so400m-long) · [UMT5 Base](https://huggingface.co/google/umt5-base)
- **Looped bottleneck.** `hdit_coarse_loops: 2` runs the same coarse block weights twice. During training, the shared RGB decoder provides supervision after each pass. Sampling decodes the final pass. Loops add compute while keeping the parameter count fixed. [Looped Diffusion Transformer](https://arxiv.org/abs/2609.40305)
- **Text attention on H100 SXM.** For supported BF16 batches of 32 images per GPU with 768 text slots, `kohaku-fa-auto` groups visible tokens and skips fully masked tiles. A two-loop teacher with 16 coarse blocks can reuse text keys and values within one no-grad forward. This uses an extra 2.25 GiB of GPU memory. The student recomputes these projections in each loop.
- **iREPA.** The training recipe projects features from a selected coarse block and aligns them spatially with frozen DINOv2 features of the clean RGB target. The projector is a training component. [iREPA paper](https://arxiv.org/abs/2512.10794) · [SimpleTuner guide](../experimental/IREPA.md)
- **Explorative Modeling (XM).** The edit experiments used two candidate noise draws per image at one sampled timestep. Training selects the candidate with the lowest loss and reuses that selection for the loop losses. This adds training compute and leaves Euler sampling unchanged. [XM paper](https://arxiv.org/abs/2607.27372) · [SimpleTuner guide](../experimental/EXPLORATION_MODELING.md)
- **Optimization and editing.** The recipe uses µP initialization, compensated BF16 AdamW, EMA, and regional compilation. The edit layout adds a zero-initialized projection for an aligned RGB reference. The `128px-edit-dca` flavour also mixes recent layer updates into image attention. [DeepCrossAttention](https://arxiv.org/abs/2502.06785)

## Whole-denoiser experts

The 512px MoE checkpoint routes each image to one of ten complete HDiT+ denoisers. The router starts from the nine noise levels in `expert_sigma_boundaries` and uses the masked SigLIP and UMT5 embeddings to choose within the current or adjacent bands. During training, 5% of examples also run a neighboring expert on the same noisy image. Their reconstruction errors supervise the router. Both CFG evaluations use the expert selected by the positive prompt.

This checkpoint sets `near_clean_probability` to 0.1. With the default flow sampler, 10% of draws come uniformly from the interval below the first boundary (σ = 0.25). Load the raw or EMA denoiser with the model class as shown below.

```python
import torch
from simpletuner.helpers.models.hdit_plus.transformer import HDiTPlusTransformer2DModel

repo = "SimpleTuner/hdit-plus-512px-moe-10e"
denoiser = HDiTPlusTransformer2DModel.from_pretrained(repo, subfolder="transformer_ema", torch_dtype=torch.bfloat16)
```

**Inference on Apple silicon.** Use `denoiser.eval().to("mps")`, move the input tensors to `"mps"`, and call the denoiser inside `torch.inference_mode()` or `torch.no_grad()`. HDiT+ uses Metal for local attention and fuses additional operations on supported FP32 shapes. Training still requires CUDA and KohakuFA-CuTe.

## Start a full training run

Use a SimpleTuner checkout with HDiT+, a CUDA environment supporting KohakuFA-CuTe neighborhood attention, and Webshart 0.9.10 or later on each worker. The example initializes the denoiser from scratch and downloads the frozen text encoders and DINOv2 teacher. It trains the full denoiser with the `256px` architecture flavour at a 512 px area target. Start with a lower `train_batch_size` if needed and configure the launch topology for your hardware. [Installation](../INSTALL.md) · [Distributed training](../DISTRIBUTED.md#webshart-cache-and-startup)

```bash
python -m pip install "webshart[hub]>=0.9.10"
simpletuner train example=hdit_plus/256px/default/public-webshart-full
```

Use `simpletuner examples copy hdit_plus/256px/default/public-webshart-full --dest config` to edit the config and `multidatabackend.json` first. For managed training, register the workers, select the example in the WebUI, and launch through the orchestrator. [Training API](../api/TUTORIAL.md)

The public recipe uses sequential shard-local sampling, online text encoding, and a step budget so eligible datasets prepare metadata window by window. It uses two coarse loops, iREPA, EMA, validation every 1,000 steps, and checkpoints every 10,000 steps. XM is optional. To try it, set `xm_enabled: true`, `xm_training_target: "noise"`, and `xm_candidate_count: 2` and adjust the batch size for the extra work. The configured shard budgets total 576 GiB per host. Place the cache directories on local SSD or NVMe and tune budgets from actual shard sizes. The example center crops only LAION Aesthetics to limit how many shards a batch touches.

With `dataloader_prefetch` enabled, HDiT+ prepares uncropped RGB pixels on a CPU thread while the accelerator encodes captions. This applies to image datasets with encode-only text embeddings and no conditioning images.

## Pixel-art checkpoints

Use a text-to-image checkpoint trained with a positive integer `pixel_size` in its transformer config. A size of 4 means each cell covers 4×4 RGB pixels. Supply `pixel_size` in each image’s metadata. The loader can infer a missing size from a clear grid. Use native crops or images already at the target size. Both dimensions must be divisible by 8 and by the cell size. This mode excludes RGB references.

Training penalizes color variation inside cells while preserving the raw prediction. Set `"pipeline_options": {"pixel_size": 4}` in a validation prompt to override the checkpoint default. The pipeline averages each cell after the last sampling step. Add `"enforce_pixel_grid": false` inside `pipeline_options` to inspect the raw result.

## Datasets

The example's standalone datasets have public image bytes and matching Webshart metadata on Hugging Face. Check the upstream dataset terms for your use.

| Dataset | Image source | Webshart index |
| --- | --- | --- |
| Midjourney V6 Recap | [Photoroom/midjourney-v6-recap](https://huggingface.co/datasets/Photoroom/midjourney-v6-recap) | [webshart/midjourney-v6-recap-metadata](https://huggingface.co/datasets/webshart/midjourney-v6-recap-metadata) |
| DALL·E 3 High Quality Captions | [ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions](https://huggingface.co/datasets/ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions) | [webshart/synthetic-dataset-1m-dalle3-high-quality-captions-metadata](https://huggingface.co/datasets/webshart/synthetic-dataset-1m-dalle3-high-quality-captions-metadata) |
| CC12M structured captions | [laion/conceptual-captions-12m-webdataset](https://huggingface.co/datasets/laion/conceptual-captions-12m-webdataset) | [webshart/cc12m-structured-captions](https://huggingface.co/datasets/webshart/cc12m-structured-captions) |
| e621 2024 WebP | [NebulaeWis/e621-2024-webp-4Mpixel](https://huggingface.co/datasets/NebulaeWis/e621-2024-webp-4Mpixel) | [webshart/e621-2024-webp-4Mpixel-webshart-indices](https://huggingface.co/datasets/webshart/e621-2024-webp-4Mpixel-webshart-indices) |
| Terminus Photo Aesthetics | [webshart/terminusresearch-photo-aesthetics](https://huggingface.co/datasets/webshart/terminusresearch-photo-aesthetics) | Image bytes and metadata |
| Terminus Photo Anatomy | [webshart/terminusresearch-photo-anatomy](https://huggingface.co/datasets/webshart/terminusresearch-photo-anatomy) | Image bytes and metadata |
| LAION Aesthetics 512 | [limingcv/LAION_Aesthetics_512](https://huggingface.co/datasets/limingcv/LAION_Aesthetics_512) | [webshart/LAION_Aesthetics_512-metadata](https://huggingface.co/datasets/webshart/LAION_Aesthetics_512-metadata) |

The H200 research run also used an image-byte capture of recaptioned [DataComp-1B](https://huggingface.co/datasets/UCSC-VLAA/Recap-DataComp-1B) on private S3. The public example omits DataComp because it needs downloadable image shards. The edit experiments used paired datasets, including [ScaleEdit-12M](https://huggingface.co/datasets/InternVL-U/ScaleEdit-12M) with [Webshart metadata](https://huggingface.co/datasets/webshart/ScaleEdit-12M-metadata), [MultiGen depth](https://huggingface.co/datasets/limingcv/MultiGen-20M_depth), [DW Pose](https://huggingface.co/datasets/dimitribarbot/dw_pose_controlnet), [OpenPose](https://huggingface.co/datasets/raulc0399/open_pose_controlnet), and a local conversion of [Danbooru OpenPose](https://huggingface.co/datasets/heziiiii/danbooru_openpose). Those require an edit layout and aligned input/target pairs.
