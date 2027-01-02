# Solstice Quickstart

[Solstice 62M](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) is a 62M parameter flow transformer that draws 32x32 pixel art sprites with transparency. It works directly on RGBA pixels, without a VAE, and reads prompts through a T5Gemma 2B text encoder. SimpleTuner trains standard LoRAs for it.

## Requirements

- Access to the gated [`google/t5gemma-2b-2b-ul2`](https://huggingface.co/google/t5gemma-2b-2b-ul2) repository. Accept its terms, then run `hf auth login`.
- About 5 GB of VRAM for the text encoder while captions are cached. It is unloaded before training.

## Start training

The example trains a gold style on a public sprite dataset:

```bash
simpletuner train example=solstice/62m/default/peft-lora
```

## Your own dataset

Use 32x32 images. Keep the transparent background: pixels with more than half alpha count as opaque. Larger pictures are resized, which blurs pixel art, so scale them down yourself with a method made for sprites. For a trigger word, start every caption with it.

```json
[
  {
    "id": "my-sprites",
    "type": "local",
    "instance_data_dir": "/datasets/my-sprites",
    "caption_strategy": "textfile",
    "crop": false,
    "resolution": 32,
    "resolution_type": "pixel",
    "minimum_image_size": 32
  },
  {
    "id": "text-embeds",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "cache/text/solstice"
  }
]
```

Captions and validation prompts get the prefix `pixel art, 32px, ` automatically, because the model was trained with it. Do not add it yourself. Text is cut at 64 tokens.

## Behaviour

- The LoRA covers all attention and feed-forward layers of the transformer blocks. Set `peft_lora_target_modules` to train fewer.
- Half of each batch is self-conditioned, and the loss weighs the outline of a sprite more than its transparent background, as in the base model's training.
- Gradient checkpointing is off, because the model is too small to need it.
- Validation uses Heun's method. 30 steps with a guidance of 4 match the base model's reference settings. Set `disable_benchmark` to `true`: the labels of the comparison with the base model cover images this small.
- Training uses the T5Gemma text encoder only. LoRAs of named characters and of some styles can come out weak, or have no effect, with the smaller [Solstice Prism](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b) text encoders. The trainer in the Solstice repository mixes the encoders to avoid this.

## Output

`pytorch_lora_weights.safetensors` uses Solstice's own LoRA format: `<module>.A` and `<module>.B` tensors, with rank and alpha in the metadata. It works with the scripts in the Solstice repository, and with `init_lora`.
