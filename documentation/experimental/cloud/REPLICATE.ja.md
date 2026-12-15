# Replicate 連携

Replicate は ML モデルを実行するクラウドプラットフォームです。SimpleTuner は Replicate の Cog コンテナシステムを使ってクラウド GPU 上で学習ジョブを実行します。

- **既定モデル:** `simpletuner/advanced-trainer-h100`
- **既定 GPU:** H100
- **選択可能なプロファイル:** `h100`, `h100-x2`, `h100-x4`, `h100-x8`, `l40s`, `l40s-x2`, `l40s-x4`, `l40s-x8`

## クイックスタート

1. [Replicate アカウント](https://replicate.com/signin)を作成し、[API トークン](https://replicate.com/account/api-tokens) を取得
2. 環境変数を設定:
   ```bash
   export REPLICATE_API_TOKEN="r8_your_token_here"
   simpletuner server
   ```
3. **Cloud → Replicate** でプラグアイコンをクリックして API 接続をテストします。セットアップを完了し、**Training defaults** でデフォルトの GPU の種類と台数を選択します。
4. **Run → Replicate** を選びます。保存済みのハードウェアプロファイルを確認するか、今回だけ使う別のプロファイルを選び、**Continue** を押します。
5. 見積額、アップロードするデータセット、成果物の保存先を確認します。ウィザードの最終ステップで **Submit Job**、Quick モードでは **Submit** を選びます。 SimpleTuner はデータをアップロードする前に、選択した学習設定を検証します。エラーがあれば修正してから再送信します。警告だけの場合は続行できます。

個人のキーを使う場合は、**Cloud → Replicate → Account → My API Credentials** でプロバイダーに **Replicate** を選び、キーを保存します。有効なキーが 1 つなら、名前にかかわらず自動的に使われます。複数ある場合は、使うキーに `api_token` という名前を付けます。個人のキーが選ばれていなければ、SimpleTuner は引き続きサーバーの共有トークンを使えます。

## データフロー

| データ種別 | 宛先 | 保持期間 |
|-----------|-------------|-----------|
| 学習画像 | Replicate アップロードサーバ（GCP） | ジョブ完了後削除 |
| 学習設定 | Replicate API | ジョブメタデータとして保存 |
| API トークン | サーバーの環境変数または WebUI の **Save & Connect** | フォームに入力したトークンはサーバーのシークレットファイルに保存されます |
| 学習済みモデル | HuggingFace Hub、S3、ローカル | ユーザー管理 |
| ジョブログ | Replicate サーバ | 30 日 |

**アップロード制限:** Replicate のファイルアップロード API は 100 MiB までのアーカイブに対応します。SimpleTuner はパッケージ済みアーカイブがこの上限を超える場合、送信をブロックします。

<details>
<summary>データ経路の詳細</summary>

1. **アップロード:** ローカル画像 → HTTPS POST → `api.replicate.com`
2. **学習:** Replicate が一時 GPU インスタンスへデータをダウンロード
3. **出力:** 学習済みモデル → 設定した宛先
4. **クリーンアップ:** ジョブ完了後に学習データを削除

詳細は [Replicate Security Docs](https://replicate.com/docs/reference/security) を参照してください。

</details>

## ハードウェアとコスト {#costs}

| ハードウェア | VRAM | コスト | 最適用途 |
|----------|------|------|----------|
| H100 | 80GB | Replicate の料金を参照 | 大規模モデル、フル微調整 |
| L40S | 48GB | Replicate の料金を参照 | 小規模な LoRA 学習 |

**Don’t ask again** を選ぶと、次回以降は保存済みの既定プロファイルを使い、ジョブの確認画面に進みます。ハードウェアの確認を再開するには、**Cloud → Replicate → Training defaults** の **Confirm hardware on Run** をオンにします。

CLI からもプロファイルを選択できます。

```bash
simpletuner cloud jobs submit my-config --hardware-profile h100-x4
```

### 典型的な学習コスト

| 学習タイプ | ステップ | 時間 | コスト |
|---------------|-------|------|------|
| LoRA (Flux) | 1000 | 30-60 分 | $2-4 |
| LoRA (Flux) | 2000 | 1-2 時間 | $4-8 |
| LoRA (SDXL) | 2000 | 45-90 分 | $3-6 |
| Full fine-tune | 5000+ | 4-12 時間 | $15-50 |

### コスト保護

選択した GPU の台数と単価から費用を見積もります。完了後は、利用可能な場合に報告された予測処理時間を使います。警告、ブロック、任意のキャンセルについては[共有の支出上限](README.md#spending-limits)をご覧ください。

## 結果の受け取り

### オプション 1: HuggingFace Hub（推奨）

1. `HF_TOKEN` 環境変数を設定
2. Publishing タブ → "Push to Hub" を有効化
3. `hub_model_id` を設定（例: `username/my-lora`）
   名前だけを指定した場合は公開トークンのアカウントが使われます。明示した `namespace/name` はそのまま使われます。

### オプション 2: Webhook によるローカルダウンロード

**Cloud → Replicate → Job updates** で **Cloudflare Tunnel** を開き、オーケストレーターのトンネルを接続するか、接続済みのものを選びます。**Use tunnel for Replicate** で公開 URL を保存します。すでに公開している場合は **Public URL** に HTTPS オリジンを入力できます。 アドレスを手動で入力した場合は **Save URL** で反映します。

モデルは `~/.simpletuner/cloud_outputs/` に保存

### オプション 3: 外部 S3

Publishing タブで S3 送信を設定（AWS S3、MinIO、Backblaze B2 など）。

## ネットワーク設定 {#network}

### API エンドポイント {#api-endpoints}

SimpleTuner が接続する Replicate のエンドポイント:

| 宛先 | 目的 | 必須 |
|-------------|---------|----------|
| `api.replicate.com` | API 呼び出し（送信、状態） | Yes |
| `*.replicate.delivery` | ファイルのアップロード/ダウンロード | Yes |
| `www.replicatestatus.com` | ステータスページ API | No（無くても動作） |
| `api.replicate.com/v1/webhooks/default/secret` | Webhook 署名シークレット | 署名付き予測更新に必要 |

### Webhook 送信元 IP {#webhook-ips}

オーケストレーターはすべての予測コールバックの署名を検証します。送信元アドレスも制限する場合は、許可リストを有効にする前に環境に合った範囲を確認してください。 [Replicate](https://replicate.com/docs/topics/webhooks/verify-webhook)

### ファイアウォール {#firewall}

**アウトバウンド（SimpleTuner → Replicate）:**

| 宛先 | ポート | 目的 |
|-------------|------|---------|
| `api.replicate.com` | 443 | API 呼び出し |
| `*.replicate.delivery` | 443 | ファイル送受信 |
| `replicate.com` | 443 | モデルメタデータ |

## 本番デプロイ

**Cloud → Replicate → Job updates** で **Cloudflare Tunnel** を開き、オーケストレーターを接続するか、接続済みのトンネルを選びます。**Use tunnel for Replicate** で公開 URL を保存します。Cloudflare Access を使用する場合は、`/api/webhooks/replicate/prediction` と `/api/webhooks/replicate/probe` へのマシンからのアクセスを許可してください。オーケストレーターは予測の更新時に Replicate の署名を検証します。プローブは疎通確認専用です。

Webhook エンドポイント: **`POST /api/webhooks/replicate/prediction`**

Cloud タブで公開 URL（パスなし）を設定すると、SimpleTuner が Webhook パスを自動付与します。

手動でリバースプロキシを運用する場合は、上記 2 つのコールバックパスをオーケストレーターに転送し、WebUI と他の API のアクセス制御は維持してください。モデルをローカルで受け取る場合は `PUT /api/cloud/storage/{bucket}/{key}` も転送すると、ジョブが自身のトークンで結果をアップロードできます。

<details>
<summary>nginx 設定</summary>

```nginx
upstream simpletuner {
    server 127.0.0.1:8080;
}

server {
    listen 443 ssl http2;
    server_name training.yourcompany.com;

    ssl_certificate     /etc/ssl/certs/training.crt;
    ssl_certificate_key /etc/ssl/private/training.key;

    location ~ ^/api/webhooks/replicate/(prediction|probe)$ {
        proxy_pass http://simpletuner;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    location / {
        allow 10.0.0.0/8;
        allow 172.16.0.0/12;
        allow 192.168.0.0/16;
        deny all;

        proxy_pass http://simpletuner;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

</details>

<details>
<summary>Caddy 設定</summary>

```caddyfile
training.yourcompany.com {
    @webhook path /api/webhooks/replicate/prediction /api/webhooks/replicate/probe
    handle @webhook {
        reverse_proxy localhost:8080
    }

    @internal remote_ip 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16
    handle @internal {
        reverse_proxy localhost:8080
    }

    respond "Forbidden" 403
}
```

</details>

<details>
<summary>Traefik 設定（Docker）</summary>

```yaml
services:
  simpletuner:
    image: simpletuner:latest
    labels:
      - "traefik.enable=true"
      - "traefik.http.services.simpletuner.loadbalancer.server.port=8080"
      - "traefik.http.routers.webhook.rule=Host(`training.yourcompany.com`) && (Path(`/api/webhooks/replicate/prediction`) || Path(`/api/webhooks/replicate/probe`))"
      - "traefik.http.routers.webhook.tls=true"
```

</details>

## Webhook 事件 {#webhook-events}

管理対象の予測コールバックで SimpleTuner が要求するイベントは `start` と `completed` です。`completed` には最終状態の `succeeded`、`failed`、`canceled` のいずれかが含まれます。 [Replicate](https://replicate.com/docs/topics/webhooks/setup-webhook)

## 排障 {#troubleshooting}

**"REPLICATE_API_TOKEN not set"**
- 导出变量：`export REPLICATE_API_TOKEN="r8_..."`
- 设置后重启 SimpleTuner

**"Invalid token" 或验证失败**
- Token 应以 `r8_` 开头
- 从 [Replicate dashboard](https://replicate.com/account/api-tokens) 生成新 token
- 检查多余空格或换行

**任务卡在 "queued"**
- Replicate 在 GPU 忙时会排队
- 查看 [Replicate status page](https://replicate.statuspage.io/)

**训练 OOM**
- 降低 batch size
- 启用 gradient checkpointing
- 使用 LoRA 而非全量微调

**Webhook 未收到事件**
- 确认隧道运行且可访问
- 检查 webhook URL 包含 `https://`
- 手动测试：`curl -X POST https://your-url/api/webhooks/replicate/probe -d '{}'`

**代理连接问题**
```bash
# Test proxy connectivity to Replicate
curl -x http://proxy:8080 https://api.replicate.com/v1/account

# Check environment
env | grep -i proxy
```

## API 参考 {#api-reference}

| Endpoint | 说明 |
|----------|-------------|
| `GET /api/cloud/providers/replicate/versions` | 列出模型版本 |
| `GET /api/cloud/providers/replicate/validate` | 验证凭据 |
| `GET /api/cloud/providers/replicate/billing` | 获取余额 |
| `PUT /api/cloud/providers/replicate/token` | 保存 API token |
| `DELETE /api/cloud/providers/replicate/token` | 删除 API token |
| `POST /api/cloud/jobs/submit` | 提交训练任务 |
| `POST /api/webhooks/replicate/prediction` | Webhook 接收端 |

## 链接

- [Replicate Documentation](https://replicate.com/docs)
- [SimpleTuner on Replicate](https://replicate.com/simpletuner/advanced-trainer-h100)
- [Replicate API Tokens](https://replicate.com/account/api-tokens)
- [Replicate Status Page](https://replicate.statuspage.io/)
