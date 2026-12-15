# クラウド学習チュートリアル

このガイドでは、クラウド GPU インフラ上で SimpleTuner の学習ジョブを実行する方法を説明します。Web UI と REST API の両方の手順を含みます。

## 前提条件

- SimpleTuner をインストール済みでサーバーが起動していること（[ローカル API チュートリアル](../../api/TUTORIAL.md#start-the-server)参照）
- キャプション付きデータセットをローカルに用意済み（ローカル学習と同じ[データセット要件](../../api/TUTORIAL.md#optional-upload-datasets-over-the-api-local-backends)）
- クラウドプロバイダーのアカウント（[対応プロバイダー](#provider-setup)参照）
- API を使う場合：`curl` と `jq` が使えるシェル

## プロバイダー設定 {#provider-setup}

クラウド学習では、選択したプロバイダーの資格情報が必要です。以下のガイドに従って設定してください。

| プロバイダー | セットアップガイド |
|----------|-------------|
| Replicate | [REPLICATE.md](REPLICATE.md#quick-start) |

設定が完了したら、このチュートリアルに戻ってジョブを送信します。

## クイックスタート

プロバイダーの設定ができたら、次の手順を実行します。

1. `http://localhost:8001` を開き **Cloud** タブへ
2. **Replicate → Account** を開き、API キーを確認します。
3. **Model**、**Training**、**Dataset** でジョブを設定します。
4. **Run → Replicate** を選びます。保存済みのハードウェアプロファイルを確認するか、今回だけ使う別のプロファイルを選び、**Continue** を押します。
5. 見積額、アップロードするデータセット、成果物の保存先を確認します。ウィザードの最終ステップで **Submit Job**、Quick モードでは **Submit** を選びます。

**アップロード制限（Replicate）:** パッケージ済みアーカイブは 100 MiB 以下である必要があります。これを超えるアップロードは送信前にブロックされます。

## 学習済みモデルの受け取り

学習完了後にモデルをどこへ送るかを事前に設定します。初回ジョブの前にいずれかを設定してください。

### オプション 1: HuggingFace Hub（推奨）

HuggingFace アカウントへ直接プッシュします。

1. 書き込み権限付きの [HuggingFace トークン](https://huggingface.co/settings/tokens) を取得
2. 環境変数を設定：
   ```bash
   export HF_TOKEN="hf_your_token_here"
   ```
3. **Publishing** タブで「Push to Hub」を有効化し、リポジトリ名を設定

### オプション 2: Webhook によるローカルダウンロード

モデルを自分のマシンに戻す方法です。サーバーをインターネットに公開する必要があります。

**Cloud → Replicate → Job updates** で **Cloudflare Tunnel** を開き、オーケストレーターのトンネルを接続するか、接続済みのものを選びます。**Use tunnel for Replicate** で公開 URL を保存します。すでに公開している場合は **Public URL** に HTTPS オリジンを入力できます。 アドレスを手動で入力した場合は **Save URL** で反映します。

モデルは `~/.simpletuner/cloud_outputs/` に保存されます

### オプション 3: 外部 S3

任意の S3 互換エンドポイント（AWS S3、MinIO、Backblaze B2、Cloudflare R2）にアップロードします。

1. **Publishing** タブで S3 設定を行う
2. エンドポイント、バケット、アクセスキー、シークレットキーを入力

## Web UI ワークフロー

### ジョブの送信

1. **Model**、**Training**、**Dataset** でジョブを設定します。
2. **Run → Replicate** を選びます。保存済みのハードウェアプロファイルを確認するか、今回だけ使う別のプロファイルを選び、**Continue** を押します。
3. 確認画面で追跡用の実行名も設定できます。
4. 見積額、アップロードするデータセット、成果物の保存先を確認します。ウィザードの最終ステップで **Submit Job**、Quick モードでは **Submit** を選びます。

**Don’t ask again** を選ぶと、次回以降は保存済みの既定プロファイルを使い、ジョブの確認画面に進みます。ハードウェアの確認を再開するには、**Cloud → Replicate → Training defaults** の **Confirm hardware on Run** をオンにします。

Vast.ai を使うには [Vast.ai GPU ワーカーを登録](README.md)し、**Run → GPU workers** で選んで **Review worker launch** を押します。

### ジョブの監視

**Job Queue** でクラウドとローカルのジョブをまとめて確認できます。

- **ステータス表示**: Queued → Running → Completed/Failed
- **ライブ進行状況**: 学習ステップ、loss 値（利用可能な場合）
- **コスト追跡**: GPU 時間に基づく推定コスト

ジョブをクリックすると詳細を確認できます：
- ジョブ設定スナップショット
- リアルタイムログ（**View Logs** をクリック）
- 操作: Cancel、Delete（完了後）

### Replicate ダッシュボード

**Training defaults** で GPU の種類と台数を選びます。時間単価は選択したすべての GPU の合計です。ブラウザーが次回の実行用に選択内容を保存します。

現在の設定と学習用データセットを確認します。**Model delivery** で出力先を確認し、**Job updates** で Webhook の公開 URL を設定できます。

フッターには選択した期間の支出が表示されます。**Manage limit** で別途共有予算を管理できます。認証情報とガイドは **Account** にあります。**Billing** で Replicate を新しいタブに開きます。

## API ワークフロー

### ジョブの送信

```bash
curl -s -X POST 'http://localhost:8001/api/cloud/jobs/submit?provider=PROVIDER' \
  -H 'Content-Type: application/json' \
  -d '{
    "config_name_to_load": "my-training-config",
    "tracker_run_name": "api-test-run"
  }' | jq
```

`PROVIDER` をプロバイダー名（例：`replicate`）に置き換えてください。

またはインライン設定で送信：

```bash
curl -s -X POST 'http://localhost:8001/api/cloud/jobs/submit?provider=PROVIDER' \
  -H 'Content-Type: application/json' \
  -d '{
    "config": {
      "--model_family": "flux",
      "--model_type": "lora",
      "--pretrained_model_name_or_path": "black-forest-labs/FLUX.1-dev",
      "--output_dir": "/outputs/flux-lora",
      "--max_train_steps": 1000,
      "--lora_rank": 16
    },
    "dataloader_config": [
      {
        "id": "training-images",
        "type": "local",
        "dataset_type": "image",
        "instance_data_dir": "/data/datasets/my-dataset",
        "caption_strategy": "textfile",
        "resolution": 1024
      }
    ]
  }' | jq
```

### ジョブ状態の監視

```bash
# ジョブ詳細
curl -s http://localhost:8001/api/cloud/jobs/JOB_ID | jq

# ジョブ一覧
curl -s 'http://localhost:8001/api/cloud/jobs?limit=10' | jq

# アクティブジョブの状態を同期
curl -s 'http://localhost:8001/api/cloud/jobs?sync_active=true' | jq
```

### ジョブログの取得

```bash
curl -s http://localhost:8001/api/cloud/jobs/JOB_ID/logs | jq '.logs'
```

### 実行中ジョブのキャンセル

```bash
curl -s -X POST http://localhost:8001/api/cloud/jobs/JOB_ID/cancel | jq
```

### 完了ジョブの削除

```bash
curl -s -X DELETE http://localhost:8001/api/cloud/jobs/JOB_ID | jq
```

## CI/CD 連携

### 冪等なジョブ送信

冪等キーで重複ジョブを防止できます：

```bash
curl -s -X POST 'http://localhost:8001/api/cloud/jobs/submit?provider=PROVIDER' \
  -H 'Content-Type: application/json' \
  -d '{
    "config_name_to_load": "my-config",
    "idempotency_key": "ci-build-12345"
  }' | jq
```

同じキーが 24 時間以内に再送されると、新規作成せず既存ジョブが返されます。

### GitHub Actions 例

```yaml
name: Cloud Training

on:
  push:
    branches: [main]
    paths:
      - 'training-configs/**'

jobs:
  train:
    runs-on: ubuntu-latest
    env:
      SIMPLETUNER_URL: ${{ secrets.SIMPLETUNER_URL }}
      SIMPLETUNER_API_KEY: ${{ secrets.SIMPLETUNER_API_KEY }}
    steps:
      - uses: actions/checkout@v4

      - name: Submit Training Job
        run: |
          RESPONSE=$(curl -fsS -H "X-API-Key: $SIMPLETUNER_API_KEY" -X POST "$SIMPLETUNER_URL/api/cloud/jobs/submit?provider=replicate" \
            -H 'Content-Type: application/json' \
            -d '{
              "config_name_to_load": "production-lora",
              "idempotency_key": "gh-${{ github.run_id }}",
              "tracker_run_name": "gh-run-${{ github.run_number }}"
            }')

          if [ "$(jq -r '.status' <<< "$RESPONSE")" = "pending_approval" ]; then
            echo "pending_approval"
            exit 1
          fi
          JOB_ID=$(jq -er 'select(.success) | .job_id' <<< "$RESPONSE")
          echo "Submitted job: $JOB_ID"
          echo "JOB_ID=$JOB_ID" >> $GITHUB_ENV

      - name: Wait for Completion
        run: |
          while true; do
            STATUS=$(curl -fsS -H "X-API-Key: $SIMPLETUNER_API_KEY" "$SIMPLETUNER_URL/api/cloud/jobs/$JOB_ID" | jq -er '.job.status')
            echo "Job status: $STATUS"

            case $STATUS in
              completed) exit 0 ;;
              failed|cancelled) exit 1 ;;
              *) sleep 60 ;;
            esac
          done
```

### API キー認証

自動化パイプラインでは、セッション認証ではなく API キーの作成を推奨します。

アカウントメニューの **API Keys** でキーを作成できます。以下の API 例では先にログインし、セッション Cookie を `cookies.txt` に保存してください。 [API チュートリアル](../../api/TUTORIAL.ja.md).

**API から:**

```bash
curl -s -X POST 'http://localhost:8001/api/auth/api-keys' \
  -H 'Content-Type: application/json' \
  -b cookies.txt \
  -d '{
    "name": "ci-pipeline",
    "expires_days": 90,
    "scoped_permissions": ["job.submit", "job.view.own"]
  }'
```

完全なキーは一度だけ返されます。安全に保管してください。

**API キーの使用：**

```bash
curl -s -X POST 'http://localhost:8001/api/cloud/jobs/submit?provider=PROVIDER' \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -d '{...}'
```

**スコープ付き権限：**

| 権限 | 説明 |
|------------|-------------|
| `job.submit` | 新規ジョブの送信 |
| `job.view.own` | 自分のジョブを閲覧 |
| `job.cancel.own` | 自分のジョブをキャンセル |
| `job.view.all` | すべてのジョブを閲覧（管理者） |

## トラブルシューティング

プロバイダー固有の問題（認証、キュー、ハードウェア）については、各プロバイダーのドキュメントを参照してください：

- [Replicate Troubleshooting](REPLICATE.md#troubleshooting)

### 一般的な問題

**データアップロードが失敗する**
- データセットのパスが存在し、読み取り可能か確認
- zip 作成用のディスク空き容量を確認
- ブラウザのコンソールまたは API レスポンスのエラーを確認

**Webhook がイベントを受信しない**
- ローカルインスタンスが外部公開されているか確認（トンネル稼働）
- Webhook URL が正しいか確認（`https://` を含む）
- SimpleTuner のターミナル出力で webhook 処理エラーを確認

## API リファレンス

### プロバイダー非依存のエンドポイント

| エンドポイント | メソッド | 説明 |
|----------|--------|-------------|
| `/api/cloud/jobs` | GET | フィルター付きジョブ一覧 |
| `/api/cloud/jobs/submit` | POST | 新規学習ジョブ送信 |
| `/api/cloud/jobs/sync` | POST | プロバイダーからジョブ同期 |
| `/api/cloud/jobs/{id}` | GET | ジョブ詳細取得 |
| `/api/cloud/jobs/{id}/logs` | GET | ジョブログ取得 |
| `/api/cloud/jobs/{id}/cancel` | POST | 実行中ジョブのキャンセル |
| `/api/cloud/jobs/{id}` | DELETE | 完了ジョブの削除 |
| `/api/cloud/metrics` | GET | ジョブとコストのメトリクス取得 |
| `/api/cloud/cost-limit/status?provider=replicate` / `/api/cloud/cost-limit/status?provider=vast` | GET | コスト上限の状態取得 |
| `/api/cloud/providers/{provider}/config` | PUT | プロバイダー設定更新 |
| `/api/cloud/storage/{bucket}/{key}` | PUT | S3 互換アップロードエンドポイント |

プロバイダー固有のエンドポイントは以下を参照：
- [Replicate API Reference](REPLICATE.md#api-reference)

OpenAPI の詳細は `http://localhost:8001/docs` を参照してください。

## 関連資料

- [README.md](README.md) – アーキテクチャ概要とプロバイダー状況
- [REPLICATE.md](REPLICATE.md) – Replicate プロバイダーの設定と詳細
- [ENTERPRISE.md](../server/ENTERPRISE.md) – SSO、承認、ガバナンス
- [エンドツーエンドのクラウド運用チュートリアル](OPERATIONS_TUTORIAL.md) – 本番運用と監視
- [エンドツーエンドのローカル API チュートリアル](../../api/TUTORIAL.md) – API によるローカル学習
- [Dataloader Configuration](../../DATALOADER.md) – データセット設定リファレンス
