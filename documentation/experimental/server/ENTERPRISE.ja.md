# エンタープライズガイド

このドキュメントでは、認証、承認ワークフロー、クォータ管理を備えたマルチユーザー環境で SimpleTuner を運用する方法を説明します。

## 1. デプロイとインフラ

### 設定方法

ほとんどのエンタープライズ機能は **Web UI**（Administration パネル）または **REST API** から設定できます。一部のインフラ設定は、設定ファイルまたは環境変数が必要です。

| 機能 | Web UI | API | 設定ファイル |
|---------|--------|-----|-------------|
| OIDC/LDAP プロバイダー | ✓ | ✓ | ✓ |
| ユーザーとロール | ✓ | ✓ | |
| 承認ルール | ✓ | ✓ | |
| クォータ | ✓ | ✓ | |
| 通知 | ✓ | ✓ | |
| ネットワークバイパス（信頼プロキシ） | | | ✓ |
| バックグラウンドのジョブポーリング | | | ✓ |
| TLS 設定 | | | ✓ |

**設定ファイル**（`simpletuner-enterprise.yaml` または `.json`）は、起動時に必要なインフラ設定にのみ必要です。SimpleTuner は次の順に検索します：

1. `$SIMPLETUNER_ENTERPRISE_CONFIG`（環境変数）
2. `./simpletuner-enterprise.yaml`（カレントディレクトリ）
3. `~/.config/simpletuner/enterprise.yaml`
4. `/etc/simpletuner/enterprise.yaml`

このファイルは `${VAR}` 構文による環境変数の展開に対応します。

### クイックスタートチェックリスト

1. `simpletuner server` で SimpleTuner を起動します。
2. ユーザーとサインインを設定するには **Administration → Manage Users** を開きます。クォータは **Administration → Quotas** で設定します。
3.  **ヘルスチェック**（本番向け）：
    *   ライブネス: `GET /api/cloud/health/live`（200 OK）
    *   レディネス: `GET /api/cloud/health/ready`（200 OK）
    *   Replicate の接続確認: `GET /api/cloud/health?include_replicate=true`

### ネットワークセキュリティと認証バイパス

<details>
<summary>信頼プロキシと内部ネットワークバイパスの設定（設定ファイルが必要）</summary>

企業環境（VPN、プライベート VPC）では、内部トラフィックを信頼したり、認証をゲートウェイに委譲したい場合があります。

**simpletuner-enterprise.yaml:**

```yaml
network:
  # ロードバランサのヘッダーを信頼（例: AWS ALB, Nginx）
  trust_proxy_headers: true
  trusted_proxies:
    - "10.0.0.0/8"
    - "192.168.0.0/16"

  # 任意: 特定の内部サブネットはログインをバイパス
  bypass_auth_for_internal: true
  internal_networks:
    - "10.10.0.0/16"  # VPN クライアント

auth:
  # ヘルスチェックは常に認証不要
  bypass_paths:
    - "/health"
    - "/api/cloud/health"
    - "/api/cloud/metrics/prometheus"
```

</details>

### ロードバランサと TLS 設定

SimpleTuner は TLS 終端のために上流のリバースプロキシを想定します。

<details>
<summary>nginx リバースプロキシ例</summary>

```nginx
server {
    listen 443 ssl http2;
    server_name trainer.internal;

    ssl_certificate /etc/ssl/certs/simpletuner.crt;
    ssl_certificate_key /etc/ssl/private/simpletuner.key;

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # WebSocket 対応（リアルタイムログ/SSE）
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_read_timeout 86400;
    }
}
```

</details>

### 可観測性（Prometheus & Logging）

**メトリクス：**
`GET /api/cloud/metrics/prometheus` をスクレイプして運用指標を取得します。
*   `simpletuner_jobs_active`: 現在のキュー深さ
*   `simpletuner_cost_usd_total` — 直近 30 日間の支出額（米ドル、ゲージ）。
*   `simpletuner_uptime_seconds`: 稼働時間

**ログ：**
`SIMPLETUNER_LOG_FORMAT=json` を設定すると Splunk/Datadog/ELK で扱いやすくなります。

<details>
<summary>データ保持期間の設定</summary>

コンプライアンス要件に合わせて保持期間を環境変数で設定します：

| 変数 | デフォルト | 説明 |
|----------|---------|-------------|
| `SIMPLETUNER_JOB_RETENTION_DAYS` | 90 | 完了ジョブの保持日数 |
| `SIMPLETUNER_AUDIT_RETENTION_DAYS` | 90 | 監査ログの保持日数 |

```bash
# SOC 2 / HIPAA: 1 年保持
export SIMPLETUNER_JOB_RETENTION_DAYS=365
export SIMPLETUNER_AUDIT_RETENTION_DAYS=365

# 自動クリーンアップを無効化（手動管理）
export SIMPLETUNER_JOB_RETENTION_DAYS=0
```

`0` にすると自動クリーンアップが無効になります。クリーンアップは毎日実行されます。

</details>

---


## 2. アイデンティティとアクセス管理（SSO）

SimpleTuner は Okta、Azure AD、Keycloak、Active Directory 向けに OIDC（OpenID Connect）と LDAP をサポートします。

### プロバイダー設定

**Web UI:** **Administration → Manage Users → Auth Providers** に移動して追加/設定します。

**API:** curl 例は [API Cookbook](#4-api-cookbook) を参照してください。

<details>
<summary>設定ファイルからの設定（IaC/GitOps 向け）</summary>

`simpletuner-enterprise.yaml` に追加します：

```yaml
oidc:
  enabled: true
  provider: "okta"  # または "azure_ad", "google"

  client_id: "0oa1234567890abcdef"
  client_secret: "${OIDC_CLIENT_SECRET}"
  issuer_url: "https://your-org.okta.com/oauth2/default"

  scopes: ["openid", "email", "profile", "groups"]

  # ID プロバイダーのグループを SimpleTuner のロールへマップ
  role_mapping:
    claim: "groups"
    admin_groups: ["ML-Platform-Admins"]
    user_groups: ["ML-Researchers"]
```

</details>

<details>
<summary>ワーカー間での OAuth State 検証</summary>

マルチワーカー構成（ロードバランサ配下の複数 Gunicorn ワーカーなど）で OIDC 認証を行う場合、OAuth state の検証は全ワーカー間で共有される必要があります。SimpleTuner は OAuth state を DB に保存することで自動的に対応します。

**仕組み：**

1. **State 生成**: OIDC ログイン開始時に暗号学的にランダムな state トークンを生成し、プロバイダー名、リダイレクト URI、10 分の有効期限と共に DB に保存します。

2. **State 検証**: コールバックが別ワーカーに到達しても、state を DB から取得し、原子的に消費します（1 回限り）。

3. **クリーンアップ**: 期限切れの state は通常運用の中で自動削除されます。

追加の設定は不要です。OAuth state はジョブ/ユーザーと同じ DB に保存されます。

**"Invalid OAuth state" が出る場合：**
1. ログイン開始から 10 分以内にコールバックが来ているか確認
2. すべてのワーカーが同じ DB を使用しているか確認
3. DB の書き込み権限を確認
4. ログ内に "Failed to store OAuth state" がないか確認

</details>

### ユーザー管理とロール

SimpleTuner は階層的なロールシステムを採用しています。ユーザーは `GET/POST /api/users` で管理できます。

| ロール | 優先度 | 説明 |
|------|----------|-------------|
| **Viewer** | 0 | ジョブ履歴とログの閲覧のみ。 |
| **Researcher** | 10 | 標準アクセス。ジョブ送信と自分の API キー管理が可能。 |
| **Lead** | 50 | 保留中ジョブの承認とチームの使用状況閲覧。 |
| **Admin** | 100 | ユーザー管理やルール設定を含むフル権限。 |

---


## 3. ガバナンスと運用

### 承認ワークフロー

認証済みのユーザーが `POST /api/cloud/jobs/submit` で Replicate に送信し、ルールまたは `require_approval` クォータに該当すると、`status: "pending_approval"` が返ります。SimpleTuner は入力を暗号化し、最長 24 時間承認を待ちます。待機中に予測は開始されず、同時実行枠も占有しません。

申請者以外の権限を持つ担当者が、**Job Queue → Approvals**または以下の API で審査します。クォータ超過の例外には管理者の承認が必要です。承認時に申請者の権限、料金、ハードウェア、クォータ、共有予算を再確認します。見積額が増えると再審査が必要です。却下または期限切れであれば実行されません。

```http
GET /api/approvals/requests?pending_only=true

POST /api/approvals/requests/{id}/approve
Content-Type: application/json

{}

POST /api/approvals/requests/{id}/reject
Content-Type: application/json

{"reason": "Over budget"}
```

<details>
<summary>承認ルールエンジン</summary>

ルールエンジンは、ジョブ送信を設定済みルールに照らして評価します。ルールは優先順に処理され、最初に一致したルールが承認要件をトリガーします。

**利用可能な条件：**

| 条件 | 説明 |
|-----------|-------------|
| `cost_exceeds` | 予測コストがしきい値（USD）を超えると発火 |
| `hardware_type` | ハードウェア種別をマッチ（glob パターン） |
| `daily_jobs_exceed` | ユーザーの 1 日ジョブ数がしきい値超過で発火 |
| `first_job` | ユーザーの初回ジョブで発火 |
| `config_pattern` | 設定名パターンに一致 |
| `provider` | 特定プロバイダー名に一致 |
| `user_level` | ユーザーが指定されたレベルを持たない場合に一致 |

**例: $50 を超えるジョブは承認必須**

```bash
curl -X POST http://localhost:8001/api/approvals/rules \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "high_cost",
    "condition": "cost_exceeds",
    "threshold": "50",
    "required_approver_level": "lead",
    "exempt_levels": ["admin"]
  }'
```

`exempt_levels` で特定ユーザーの承認を免除できます。また `applies_to_provider`/`applies_to_level` でルールの適用範囲を限定できます。

</details>

承認操作には Web UI、CLI、API を使います。メールへの返信では実行を許可できません。Vast.ai のワーカー作成・再起動やボリューム購入には別途支出チェックが適用されます。Webhook の診断には直接テストを使います。Replicate の外部テストは課金対象になり得るため、`job.submit`、`hardware_info.cpu.cost_per_second` の設定、承認なしで支出できる権限が必要です。

ワーカーの再試行（`POST /api/cloud/jobs/{job_id}/retry`）はワーカースケジューラが処理します。送信 API で Replicate に再送信するときは、新規送信と同じ承認ルールが適用されます。キーを変える前に[再試行の動作](../cloud/IDEMPOTENCY_AND_QUOTAS.md)を確認してください。

### ジョブキューと同時実行

スケジューラはリソースを公平に利用できるよう管理します。詳細は [専用ドキュメント](../../JOB_QUEUE.md) を参照してください。

*   **優先度:** Admin > Lead > Researcher > Viewer
*   **同時実行:** 全体およびユーザー単位で制限
    *   UI で更新: **Job Queue → Scheduler → Limits**（管理者のみ）
    *   API で更新: `POST /api/queue/concurrency` に `{"max_concurrent": 10, "user_max_concurrent": 3}`

### ジョブ状態ポーリング（Webhook 不要）

Webhook を公開できない環境向けに、SimpleTuner はバックグラウンドポーラーを提供します。

`simpletuner-enterprise.yaml` に追加：

```yaml
background:
  job_status_polling:
    enabled: true
    interval_seconds: 30
```

このサービスは 30 秒ごとにプロバイダー API を問い合わせ、ローカル DB を更新し、SSE 経由で UI にリアルタイム反映します。

### API キーローテーション

クラウドプロバイダー資格情報の安全な管理については、**API Cookbook** と [Cloud Training](../cloud/README.md) の詳細を参照してください。

---


## 4. API Cookbook

<details>
<summary>OIDC/LDAP 設定例</summary>

**Keycloak（OIDC）：**
```bash
curl -X POST http://localhost:8001/api/auth/external/providers \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "keycloak",
    "provider_type": "oidc",
    "enabled": true,
    "config": {
      "issuer": "https://keycloak.example.com/realms/ml-training",
      "client_id": "simpletuner",
      "client_secret": "your-client-secret",
      "scopes": ["openid", "email", "profile", "roles"],
      "roles_claim": "realm_access.roles"
    }
  }'
```

**LDAP / Active Directory：**
```bash
curl -X POST http://localhost:8001/api/auth/external/providers \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "corporate-ad",
    "provider_type": "ldap",
    "enabled": true,
    "level_mapping": {
      "CN=ML-Admins,OU=Groups,DC=corp,DC=com": ["admin"]
    },
    "config": {
      "server": "ldaps://ldap.corp.com:636",
      "base_dn": "DC=corp,DC=com",
      "bind_dn": "CN=svc-simpletuner,OU=Service Accounts,DC=corp,DC=com",
      "bind_password": "service-account-password",
      "user_search_filter": "(sAMAccountName={username})",
      "use_ssl": true
    }
  }'
```

</details>

<details>
<summary>ユーザー管理の例</summary>

**Researcher を作成：**
```bash
curl -X POST http://localhost:8001/api/users \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "email": "researcher@company.com",
    "username": "jsmith",
    "password": "secure_password_123",
    "level_names": ["researcher"]
  }'
```

**カスタム権限の付与：**
```bash
curl -X POST http://localhost:8001/api/users/123/permissions \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"permission_name": "admin.approve", "granted": true}'
```

</details>

<details>
<summary>資格情報管理</summary>

SimpleTuner には API 資格情報の追跡、ローテーション、監査のためのライフサイクル管理が含まれます。

**資格情報の解決順:** ジョブ送信時、ユーザー単位の資格情報が優先され、無い場合はグローバル資格情報（環境変数）にフォールバックします。

| シナリオ | ユーザー単位 | グローバル | 動作 |
|----------|--------|--------|----------|
| **共有組織キー** | ❌ | ✅ | 全ユーザーが組織の API キーを共有 |
| **BYOK** | ✅ | ❌ | 各ユーザーが自分のキーを提供 |
| **ハイブリッド** | 一部 | ✅ | キーがあるユーザーはそれを使用、他はグローバル |

**ローテーション:** **Administration → Manage Users → Users** → ユーザー → **Cloud Provider Credentials** → **Rotate**。90 日以上更新がない資格情報は警告バッジが表示されます。

</details>

#### 外部オーケストレーション {#external-orchestration-airflow}

<details>
<summary>Airflow の例</summary>

```python
def submit_and_wait(job_config, provider="replicate", **context):
    resp = requests.post(
        "http://localhost:8001/api/cloud/jobs/submit",
        params={"provider": provider},
        json={**job_config, "idempotency_key": context["run_id"]},
        headers={"X-API-Key": TOKEN}
    )
    resp.raise_for_status()
    result = resp.json()
    if not result["success"]:
        raise RuntimeError(result["error"])
    if result["status"] == "pending_approval":
        return result
    job_id = result["job_id"]

    while True:
        status = requests.get(f"http://localhost:8001/api/cloud/jobs/{job_id}", headers={"X-API-Key": TOKEN})
        status.raise_for_status()
        state = status.json()["job"]["status"]
        if state in ("completed", "failed", "cancelled"):
            return status.json()
        time.sleep(30)
```

</details>

---


## 5. トラブルシューティング

**ヘルスチェック失敗**
*   `503 Service Unavailable`: DB 接続を確認。
*   `Degraded`: オプションコンポーネント（クラウド API など）が未接続/未設定の可能性。

**認証の問題**
*   **OIDC リダイレクトループ:** `issuer_url` が完全一致しているか確認（末尾スラッシュに注意）。
*   **内部認証バイパス:** ログに "Auth bypassed for IP..." が出ているか確認。ロードバランサが正しい `X-Real-IP` を渡しているか確認。

**ジョブ更新が止まる**
*   Webhook が使えない場合、`simpletuner-enterprise.yaml` の **Job Status Polling** を有効化。
*   `GET /api/cloud/metrics/prometheus` の `simpletuner_jobs_active` を確認。

**メトリクスが出ない**
*   Prometheus が `/api/cloud/metrics/prometheus` をスクレイプしているか確認（`/metrics` だけではありません）。

---


## 6. 組織とチームクォータ

SimpleTuner は階層的な組織/チーム構造と天井型クォータ（ceiling）をサポートします。

### 階層

```
Organization (quota ceiling)
    └── Team (quota ceiling, bounded by org)
         └── User (limit, bounded by team and org)
```

### 天井モデル

クォータの種類ごとにユーザー設定、該当する最優先ロール、グローバル既定値の順で選びます。組織とチームの上限はプロバイダーをまたいで**メンバーごと**に適用され、すべてのブロックが有効です。10 ドルで警告、所属チームの上限が 20 ドルと 80 ドルの場合、10 ドルで警告され、20 ドルを超える支出は拒否されます。組織の上限より高いチーム上限を設定すると HTTP 400 が返ります。`local_gpus` は組織のみが設定でき、共有台数を `block` で制限します。

Replicate と Vast.ai にはそれぞれ全ユーザーで共有する米ドル建ての予算があります。対象は直近 24 時間、7 日間、30 日間のいずれかです。受付時には予約額も含めます。Replicate は過去 90 日間に同じプロファイルで完了したジョブの平均所要時間を使い、履歴がなければ 1 分間を予約します。レンタルも 1 分間です。日次グラフでは完了したジョブの料金を UTC の完了日に計上し、計測区間は日別に分割します。長時間の実行や請求の遅れで予算を超える場合があります。

<details>
<summary>API 例</summary>

**組織を作成：**
```bash
curl -X POST http://localhost:8001/api/orgs \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "ML Research", "slug": "ml-research"}'
```

**組織クォータ上限を設定：**
```bash
curl -X POST http://localhost:8001/api/orgs/1/quotas \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"quota_type": "concurrent_jobs", "limit_value": 100, "action": "block"}'
```

**チームを作成：**
```bash
curl -X POST http://localhost:8001/api/orgs/1/teams \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"name": "NLP Team", "slug": "nlp"}'
```

**ユーザーをチームに追加：**
```bash
curl -X POST http://localhost:8001/api/orgs/1/teams/1/members \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"user_id": 123, "role": "member"}'
```

</details>

### クォータとコスト上限のアクション

`warn` と `notify` は新規支出を許可し、`block` は拒否します。管理者がプロバイダーのブロック設定で `cost_limit_stop_running` を別途有効にしない限り、実行中の作業は続行します。停止すると進捗が失われ、ストレージ料金が引き続き発生する可能性があります。`require_approval` はクォータ専用です。承認を申請できない操作では、この費用クォータを超える購入は拒否されます。

通知チャネルと受信設定を構成してください。サーバーは約 30 秒ごとに 80% の警告と 100% の上限到達を確認します。配信済みの通知は使用率が下がって再び上がったときに再送されます。管理者も受信設定が必要です。プロバイダーの通知は発生済みの支出に基づくため、予約額によって通知前に購入が拒否される場合があります。

<details>
<summary>コスト上限の設定</summary>

プロバイダーの共有コスト上限は **Cloud → Replicate → Manage limit**、**Cloud → Vast.ai → Configuration**、またはプロバイダー設定 API で設定します。

```bash
curl -X PUT http://localhost:8001/api/cloud/providers/replicate/config \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "cost_limit_enabled": true,
    "cost_limit_amount": 500.00,
    "cost_limit_period": "monthly",
    "cost_limit_action": "block",
    "cost_limit_stop_running": false
  }'
```

ステータス確認: `GET /api/cloud/cost-limit/status?provider=replicate` / `GET /api/cloud/cost-limit/status?provider=vast`

</details>

---


## 7. 制限事項

### ワークフロー/パイプラインジョブ（DAG）

SimpleTuner はジョブ依存関係や、あるジョブの出力が次のジョブに渡るような多段ワークフローをサポートしません。各クラウドジョブは独立しています。

**推奨:** Airflow、Prefect、Dagster などの外部オーケストレーションツールで REST API を通じて連携してください。上の [Airflow 例](#external-orchestration-airflow) を参照。

### 学習再開

管理対象ワーカーで動くジョブを計画停止する前に、[永続チェックポイントを要求します](../../api/TUTORIAL.md#request-a-durable-worker-checkpoint)。保存成功の通知を待ち、代替ワーカーから完全なチェックポイントを読み取れることを確認します。その URI を `resume_from_checkpoint` に指定し、同じモデル、データセット設定、学習トポロジーで再開します。すでに中断している場合は、中断前に保存した完全なチェックポイントを使います。

Replicate に直接送信したジョブは個別に実行されます。実行が停止した場合は、互換性のある学習設定と次の実行からアクセスできる完全なチェックポイントを指定し、新しいジョブを送信します。自動フェイルオーバーとチェックポイントの自動復元には別途オーケストレーションが必要です。

<details>
<summary>UI 機能リファレンス</summary>

| 機能 | UI の場所 | API |
|---------|-------------|-----|
| 組織とチーム | Administration → Manage Users → Orgs | `/api/orgs` |
| クォータ | Administration → Quotas | `/api/quotas`, `/api/orgs/{id}/quotas`, `/api/orgs/{id}/teams/{team_id}/quotas` |
| OIDC/LDAP | Administration → Manage Users → Auth Providers | `/api/auth/external/providers` |
| ユーザー | Administration → Manage Users → Users | `/api/users` |
| 監査ログ | Sidebar → Audit Log | `/api/audit` |
| キュー | Job Queue → Scheduler → Limits | `/api/queue/concurrency` |
| 承認 | Job Queue → Approvals | `/api/approvals/requests` |

認証未設定（シングルユーザー）または管理者権限の場合に Administration セクションが表示されます。

</details>

<details>
<summary>エンタープライズのオンボーディングフロー</summary>

Admin パネルには、認証 → 組織 → チーム → クォータ → 資格情報の順に設定するガイド付きオンボーディングがあります。

| ステップ | 機能 |
|------|---------|
| 1 | 認証（OIDC/LDAP） |
| 2 | 組織 |
| 3 | チーム |
| 4 | クォータ |
| 5 | 資格情報 |

各ステップは完了/スキップ可能で、状態はブラウザの localStorage に保存されます。

</details>

---


## 8. 通知システム

SimpleTuner には、ジョブ状態、承認、クォータ、システムイベント向けのマルチチャネル通知システムがあります。

| チャネル | 用途 |
|---------|----------|
| **Email** | 承認依頼、ジョブ完了（SMTP） |
| **Webhook** | CI/CD 連携（JSON + HMAC 署名） |
| **Slack** | チーム通知（Incoming Webhook） |

**Administration → Notifications** または API で設定します。

<details>
<summary>イベント種別</summary>

| カテゴリ | イベント |
|----------|--------|
| Approval | `approval.required`, `approval.granted`, `approval.rejected`, `approval.expired` |
| Job | `job.submitted`, `job.started`, `job.completed`, `job.failed`, `job.cancelled` |
| Quota | `quota.warning`, `quota.exceeded`, `cost.warning`, `cost.exceeded` |
| System | `system.provider_error`, `system.provider_degraded`, `system.webhook_failure` |
| Auth | `auth.login_failure`, `auth.new_device` |

</details>

<details>
<summary>チャネル設定例</summary>

**Email:**
```bash
curl -X POST http://localhost:8001/api/cloud/notifications/channels \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "channel_type": "email",
    "name": "Primary Email",
    "smtp_host": "smtp.gmail.com",
    "smtp_port": 587,
    "smtp_use_tls": true
  }'
```

**Slack:**
```bash
curl -X POST http://localhost:8001/api/cloud/notifications/channels \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "channel_type": "slack",
    "name": "Training Alerts",
    "webhook_url": "https://hooks.slack.com/services/T00/B00/xxxx"
  }'
```

**Webhook:** ペイロードは HMAC-SHA256 で署名（`X-SimpleTuner-Signature` ヘッダー）。

</details>

---


## 9. リソースルール

リソースルールは、設定、ハードウェア種別、出力パスに対して glob パターンで細かなアクセス制御を行います。

| タイプ | パターン例 |
|------|----------------|
| `config` | `team-x-*`, `production-*` |
| `hardware` | `gpu-a100*`, `*-80gb` |
| `provider` | `replicate`, `runpod` |

ルールは **allow/deny** と「最も許可的なルールが優先」のロジックで処理されます。**Administration → Manage Users → Rules** から設定します。

<details>
<summary>ルール例</summary>

**チーム分離:** Researcher は "team-x-" で始まる設定のみ利用可
```
Level: researcher
Rules:
  - config: "team-x-*" → allow
  - config: "*" → deny
```

**ハードウェア制限:** Researcher は T4/V100 のみ、Lead は全て可
```
Level: researcher → hardware: "gpu-t4*" allow, "gpu-v100*" allow
Level: lead → hardware: "*" allow
```

</details>

---


## 10. 権限マトリクス

<details>
<summary>完全な権限マトリクス</summary>

### ジョブ権限

| 権限 | Viewer | Researcher | Lead | Admin |
|------------|:------:|:----------:|:----:|:-----:|
| `job.submit` | | ✓ | ✓ | ✓ |
| `job.view.own` | ✓ | ✓ | ✓ | ✓ |
| `job.view.all` | | | ✓ | ✓ |
| `job.cancel.own` | | ✓ | ✓ | ✓ |
| `job.cancel.all` | | | | ✓ |
| `job.priority.high` | | | ✓ | ✓ |
| `job.bypass.queue` | | | | ✓ |
| `job.bypass.approval` | | | | ✓ |

### 設定権限

| 権限 | Viewer | Researcher | Lead | Admin |
|------------|:------:|:----------:|:----:|:-----:|
| `config.view` | ✓ | ✓ | ✓ | ✓ |
| `config.create` | | ✓ | ✓ | ✓ |
| `config.edit.own` | | ✓ | ✓ | ✓ |
| `config.edit.all` | | | | ✓ |

### 管理権限

| 権限 | Viewer | Researcher | Lead | Admin |
|------------|:------:|:----------:|:----:|:-----:|
| `admin.users` | | | | ✓ |
| `admin.approve` | | | ✓ | ✓ |
| `admin.audit` | | | ✓ | ✓ |
| `admin.config` | | | | ✓ |
| `queue.approve` | | | ✓ | ✓ |
| `queue.manage` | | | | ✓ |

### 組織/チーム権限

| 権限 | Viewer | Researcher | Lead | Admin |
|------------|:------:|:----------:|:----:|:-----:|
| `org.view` | | | ✓ | ✓ |
| `org.create` | | | | ✓ |
| `team.view` | | | ✓ | ✓ |
| `team.create` | | | ✓ | ✓ |
| `team.manage.members` | | | ✓ | ✓ |

</details>

**権限オーバーライド:** 個別ユーザーに対して **Administration → Manage Users → Users → Permission Overrides** で付与/拒否できます。
