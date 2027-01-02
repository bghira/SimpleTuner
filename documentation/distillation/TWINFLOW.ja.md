# TwinFlow（RCGM）少ステップ学習

TwinFlow は **recursive consistency gradient matching（RCGM）** を中心にした軽量な少ステップレシピです。**`distillation_method` のメイン選択肢ではありません**。`twinflow_*` フラグで明示的に有効化します。Hub から取得した設定では `twinflow_enabled` は既定で `false` にされ、通常の Transformer 設定を変更しません。

SimpleTuner における TwinFlow:
* 対応する flow matching モデルを使用します。SimpleTuner 5.2.0 では Diff2Flow ブリッジと敵対学習ブランチは内部機能で、トレーナーの設定からは有効にできません。
* 既定では EMA 教師。教師/CFG パスの前後で RNG のキャプチャ/復元が **常に有効** で、参照 TwinFlow 実行に合わせます。
* 負時間の意味を扱う符号埋め込みは Transformer に配線済みですが、`twinflow_enabled` が true のときのみ使用されます。フラグなしの HF 設定は挙動が変わりません。
* HDiT+ は RCGM で各区間の平均速度を学習し、瞬時速度の誤差を `twinflow_realvel` に記録します。他のモデルでは実速度の損失も最適化します。
* W&B ログでは TwinFlow の軌跡散布図（理論は未検証）をデバッグ目的で出力できます。

---

## クイック設定（flow-matching モデル）

通常の設定に TwinFlow の項目を追加します（`distillation_method` は未設定/null）:

```json
{
  "model_family": "sd3",
  "model_type": "lora",
  "pretrained_model_name_or_path": "stabilityai/stable-diffusion-3.5-large",
  "output_dir": "output/sd3-twinflow",

  "distillation_method": null,
  "use_ema": true,

  "twinflow_enabled": true,
  "twinflow_target_step_count": 2,

  "learning_rate": 1e-4,
  "train_batch_size": 1,
  "gradient_accumulation_steps": 4,
  "mixed_precision": "bf16",
  "validation_guidance": 0.0,
  "validation_num_inference_steps": 2
}
```

---

## 想定される結果（論文データ）

arXiv:2512.05150（PDF テキスト）より:
* 推論ベンチマークは **単一の A100（BF16）** で、スループット（batch=10）とレイテンシ（batch=1）を 1024×1024 で測定。具体的な数値は記載されておらず、ハードウェア条件のみ。
* **GPU メモリ比較**（1024×1024）では、Qwen-Image-20B（LoRA）と SANA-1.6B で TwinFlow が DMD2 / SANA-Sprint より OOM しにくいことが示されています。
* 学習設定（表 6）には **バッチサイズ 128/64/32/24** と **学習ステップ 30k〜60k（または 7k〜10k の短期）** が記載。学習率は一定、EMA 減衰は 0.99 が多い。
* PDF には総 GPU 数、ノード構成、実行時間は **記載されていません**。

これらは方向性の参考であり、保証ではありません。正確なハードウェア/ランタイムは著者確認が必要です。

---

## 主なオプション

* `twinflow_enabled=true` で RCGM を有効にします。`distillation_method` は未設定にし、スケジュールサンプリングは無効にします。
* `twinflow_target_step_count` は検証のステップ数（通常 1〜4）を指定します。学習ではさまざまな区間をサンプリングし、検証ではガイダンスを `0.0` にします。
* `use_ema: true` を指定すると、TwinFlow は EMA の重みを教師として使用します。
* RNG キャプチャ/復元: 参照 TwinFlow 実装に合わせるため常時有効。無効化スイッチはありません。
* 符号埋め込み: `twinflow_enabled` が true のとき、`timestep_sign` をサポートする Transformer に `twinflow_time_sign` を渡します。false の場合は追加埋め込みを使いません。

---

## 学習 & 検証フロー

1. 通常の flow matching と同じようにトレーニングします。`use_ema` を有効にし、Scheduled Sampling と蒸留は無効にします。
2. 検証では **TwinFlow/UCGM スケジューラ** に自動で切り替わり、`twinflow_target_step_count` ステップ、`guidance_scale=0.0` を使用します。 HDiT+ の検証が 1〜2 ステップの場合はきれいな画像を予測し、次のステップ用にノイズを加えます。3 ステップ以上では次の終点を直接予測します。エクスポートしたパイプラインの `TwinFlowScheduler` に `stochast_ratio=0.0` を設定すると、この決定論的な動作を再現できます。
3. エクスポートしたパイプラインでは、スケジューラを手動で付与します:

```python
from simpletuner.helpers.training.custom_schedule import TwinFlowScheduler

pipe = ...  # your loaded diffusers pipeline
pipe.scheduler = TwinFlowScheduler(num_train_timesteps=1000, prediction_type="flow_matching", shift=1.0)
pipe.scheduler.set_timesteps(num_inference_steps=2, device=pipe.device)
result = pipe(prompt="A cinematic portrait, 35mm", guidance_scale=0.0, num_inference_steps=2).images
```

---

## ログ

* `report_to=wandb` かつ `twinflow_enabled=true` の場合、TwinFlow の軌跡散布図（σ vs tt vs sign）を実験的にログ出力できます。デバッグ用途のみで、UI 上は “experimental/theory unverified” と表示されます。

---

## トラブルシューティング

* 1 ステップで結果が良くない場合は、`twinflow_target_step_count` を 2〜4 にしてガイダンス `0.0` で試してください。
* HDiT+ は正の時間を使うため `timestep_sign` は不要です。Transformer の重みから全体の学習を始めてください。追加した終点時刻の埋め込みは初期状態でゼロを出力します。この埋め込みを含まないチェックポイントではオプティマイザと EMA のパラメータ構成が異なります。
