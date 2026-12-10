# AnyFlow 継続学習クイックスタート

このガイドは downstream Wan dataset で AnyFlow training objective を継続するためのものです。実装概要は [AnyFlow](../experimental/ANYFLOW.ja.md) を参照してください。

NVIDIA AnyFlow の公開 checkpoints は full transformer weights を含む Diffusers pipeline であり、LoRA adapter ではありません。これらの repository を `init_lora` に指定しないでください。`init_lora` は SimpleTuner-compatible な LoRA file または repository がある場合だけ使います。

## 使う checkpoint

pretrained transformer には bidirectional T2V AnyFlow checkpoint を使います:

- `nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers`
- `nvidia/AnyFlow-Wan2.1-T2V-14B-Diffusers`

text encoder、tokenizer、VAE、scheduler には original Wan checkpoint を使います:

- `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`
- `Wan-AI/Wan2.1-T2V-14B-Diffusers`

FAR checkpoints (`nvidia/AnyFlow-FAR-*`) は causal AnyFlow transformer architecture を使うため、この SimpleTuner quickstart の対象ではありません。

## 設定例

通常の Wan quickstart config から始め、model と distillation の fields を変更します:

```json
{
  "model_family": "wan",
  "model_type": "lora",
  "pretrained_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_t5_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_vae_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_transformer_model_name_or_path": "nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_transformer_subfolder": "transformer",
  "data_backend_config": "config/wan/multidatabackend.json",
  "output_dir": "output/wan-anyflow-lora",
  "lora_rank": 32,
  "lora_alpha": 32,
  "train_batch_size": 1,
  "gradient_accumulation_steps": 1,
  "learning_rate": 0.0001,
  "max_train_steps": 1000,
  "distillation_method": "anyflow",
  "distillation_config": {
    "anyflow": {
      "stage": "forward",
      "diffusion_ratio": 0.5,
      "consistency_ratio": 0.25,
      "central_difference_epsilon": 0.005,
      "gate_value": 0.25,
      "deltatime_type": "r",
      "loss_weight": 1.0
    }
  }
}
```

SimpleTuner directory から training を実行します:

```bash
simpletuner train
```

出力される LoRA は distilled AnyFlow transformer から継続し、downstream fine-tuning 中も AnyFlow objective を維持します。

## AnyFlow LoRA がある場合

extracted AnyFlow LoRA が別途公開されている場合は、original Wan base checkpoint を使い、adapter を `init_lora` で読み込みます:

```json
{
  "model_family": "wan",
  "model_type": "lora",
  "pretrained_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_t5_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_vae_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "init_lora": "your-org/anyflow-wan21-1.3b-lora",
  "lora_rank": 32,
  "lora_alpha": 32,
  "distillation_method": "anyflow"
}
```

LoRA rank と target modules は published adapter と一致している必要があります。full transformer checkpoint は `init_lora` の有効な値ではありません。

## LoRA extraction について

full AnyFlow transformer から LoRA を抽出することは原理的には可能ですが、training option ではなく conversion project です。SimpleTuner には experimental scripts があります:

```bash
python scripts/extract_peft_lora.py \
  Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers \
  output/anyflow-wan21-1.3b-r32.safetensors \
  --rank 32
```

LyCORIS/LoCon の場合は、同じ arguments と `--algo locon` で `scripts/extract_lycoris_adapter.py` を使います。

conversion は matching Wan base transformer と AnyFlow transformer を読み込み、matching linear-layer weights の delta を計算し、low-rank LoRA matrices に factorize し、compatible adapter として保存して検証します。

これは approximate で rank-dependent です。default target は SimpleTuner の Wan PEFT defaults (`to_q,to_k,to_v,to_out.0`) と一致します。`--target-modules all-linear` は downstream config も同じ modules を target する場合だけ使ってください。

## 現在の制限

- public NVIDIA AnyFlow model license は noncommercial です。derived adapters を公開する前に upstream model card を確認してください。
- AnyFlow validation は registered FlowMap-capable pipelines 向けに distiller scheduler hook で接続されています。custom/external validation path では `r_timestep` または `timestep_r` を model component に渡す必要があります。
- on-policy stage は現在、その discriminator が凍結 base transformer を共有できるように、標準 PEFT LoRA を必要とします。

## AnyFlow 2 · 軌道蒸留

対象のモデルとバリアントで動作する画像・動画・音声用の設定から始めます。`distillation_method=anyflow2` を指定し、v1 の `stage` と `deltatime_type` を削除します。参照画像、編集マスク、キーフレーム、音声や音楽の条件を含む既存のデータローダーを使用します。これらのモデルでは `data_free_latent_shape` を省略します。

```json
{
  "distillation_method": "anyflow2",
  "validation_guidance": 1.0,
  "validation_num_inference_steps": 4,
  "distillation_config": {
    "anyflow2": {"rollout_step_choices": [4], "guidance_scale": 1.0}
  }
}
```

SimpleTuner の検証では区間ヘッドが自動的に有効になります。学習済みヘッドとスケジューラを取り付けたネイティブパイプラインを直接呼び出す場合は、`with pipe.scheduler.prediction_context():` の中で実行してください。

### Wan T2V / Anima

Wan の参照設定はグローバルバッチ 16、教師のガイダンス 5、推論はガイダンス 1 で 4 ステップです。公開 EMA を変換し、元の 14B モデルに `init_lora` で読み込みます。Anima では Anima 自身の重みから学習します。

```bash
python scripts/convert_anyflow2_wan.py AnyFlow2-Wan2.1-T2V-14B-4step.pt wan-anyflow2.safetensors
```

モデルに対応するキャプション用設定例を使用してください。エクスポートしたアダプターには基底数、シフト、最終ステップのスケールが保存されます。

- `wan/t2v-480p-14b-2.1/default/anyflow2.peft-lora`
- `anima/base-v1.0/default/anyflow2.peft-lora`

コピーした `dataloader.json` を `data_backend_config` に指定し、その `instance_data_dir` にキャプションのディレクトリを設定します。同梱の JSONL 4 件は動作確認用です。Wan の設定は各データ並列ランクで各役割に 1 件を使用します。参照設定のグローバルバッチサイズ 16 を得るには、16 ランクで実行するか、ランクごとのバッチサイズと勾配累積回数を調整してください。各オプティマイザは独立したバッチを使用します。
