# FlexAttention ガイド

**FlexAttention は CUDA デバイスが必要です。**

FlexAttention は PyTorch 2.5.0 で導入されたブロック単位の Attention カーネルです。SDPA 計算をプログラマブルなループに書き換えることで、CUDA を書かずにマスク戦略を表現できます。Diffusers は新しい `attention_backend` ディスパッチャ経由で公開しており、SimpleTuner はこれを `--attention_mechanism=flex` に接続しています。

> ⚠️ FlexAttention は上流でまだ「prototype」扱いです。ドライバ、CUDA バージョン、または PyTorch ビルドを変更すると再コンパイルが必要になる可能性があります。

## 前提条件

1. **Ampere+ GPU** – NVIDIA SM80（A100）、Ada（4090/L40S）、Hopper（H100/H200）に対応しています。古いカードはカーネル登録時の能力チェックで失敗します。
2. コンパイルの前提条件は [CUDA 拡張機能](../INSTALL.ja.md#cuda-extensions)を参照してください。PyTorch の wheel と一致するツールチェーンを使います。

## カーネルのビルド

PyTorch はコンパイル対象のアテンション関数を初めて実行するときにカーネルをコンパイルします。CUDA マシンの SimpleTuner 環境で次のチェックを実行すると、学習前にコンパイラのエラーを確認できます。

```bash
python - <<'PYCODE'
import torch
from torch.nn.attention.flex_attention import flex_attention

run_attention = torch.compile(flex_attention)
sample = torch.randn(1, 1, 128, 64, device="cuda", dtype=torch.bfloat16)
output = run_attention(sample, sample, sample)
torch.cuda.synchronize()
print(output.shape)
PYCODE
```

## SimpleTuner で FlexAttention を有効化

`config.json` でバックエンドを選択します。

```json
{
  "attention_mechanism": "flex"
}
```

期待される動作:

- Diffusers の `attention_backend` を使う Transformer ブロック（Flux、Wan 2.2、LTXVideo、QwenImage など）のみが経路に乗ります。従来の SD/SDXL UNet は PyTorch SDPA を直接使うため、FlexAttention の影響はありません。
- FlexAttention は現在 BF16/FP16 テンソルのみ対応です。FP32 または FP8 の重みを使うと `ValueError: Query, key, and value must be either bfloat16 or float16` が発生します。
- バックエンドは `is_causal=False` のみを許容します。マスクを渡すとカーネルが期待するブロックマスクに変換されますが、任意のラグドマスクはまだ未対応です（上流と同じ挙動）。

## トラブルシューティングチェックリスト

| 症状 | 対処 |
| --- | --- |
| `RuntimeError: Flex Attention backend 'flex' is not usable because of missing package` | PyTorch が 2.5 未満、または CUDA を含んでいません。新しい CUDA ホイールを導入してください。 |
| `Could not compile flex_attention kernels` | コンパイルの前提条件は [CUDA 拡張機能](../INSTALL.ja.md#cuda-extensions)を参照してください。PyTorch の wheel と一致するツールチェーンを使います。 |
| `ValueError: Query, key, and value must be on a CUDA device` | FlexAttention は CUDA 専用です。Apple/ROCm ではバックエンド設定を外してください。 |
| Training never switches to the backend | Diffusers の `dispatch_attention_fn` を既に使っているモデルファミリー（Flux/Wan/LTXVideo）であることを確認してください。標準 SD UNet はどのバックエンドを選んでも PyTorch SDPA を使い続けます。 |

より詳細な内部仕様と API フラグは上流ドキュメントを参照してください: [PyTorch FlexAttention docs](https://docs.pytorch.org/docs/stable/nn.attention.flex_attention.html)。
