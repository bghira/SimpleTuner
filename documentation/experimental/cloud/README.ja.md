# クラウド学習システム

> **ステータス:** Experimental
>
> **利用可能:** Web UI（Cloud タブ）

SimpleTuner のクラウド学習システムは、独自のインフラを構築せずにクラウド GPU プロバイダ上で学習ジョブを実行できます。複数プロバイダを追加できるようプラガブルに設計されています。

## 概要

クラウド学習システムが提供するもの:

- **統合ジョブ追跡** - ローカルとクラウドの学習ジョブを一元管理
- **自動データ梱包** - ローカルデータセットを自動でパッケージ化してアップロード
- **結果配布** - HuggingFace、S3、ローカルダウンロードへ送信可能
- **コスト追跡** - プロバイダ別の支出を監視し、上限を設定
- **設定スナップショット** - git で学習設定をバージョン管理（任意）

## Git Mirror · Cloudflare Artifacts {#git-mirror-artifacts}

1. **Cloud → Cloudflare → Overview** でアカウント ID と **Artifacts Read and Edit** 権限を持つ API トークンを保存します。R2 や Workers で使用中の権限も残してください。
2. **Settings → Backups** で **Git Mirror** を有効にします。Git Mirror を開き、必要に応じてローカルリポジトリを初期化し、**Remote type** で **Cloudflare Artifacts** を選択します。
3. 名前空間とリポジトリ名を入力します。新規作成時のみ **Create a new repository** を選択します。接続すると `origin` が置き換わります。この時点ではコミットは転送されません。
4. 共有前にブランチと履歴を確認してください。手動で転送するには **Allow push/pull** を有効にします。自動プッシュには **Auto-commit on save** と **Push after snapshot** を有効にして保存します。転送ごとに短期間有効なリポジトリトークンが使われ、プッシュに失敗してもローカルコミットは残ります。

## 共有の支出上限 {#spending-limits}

**Cloud** で **Replicate → Manage limit** または **Vast.ai → Configuration** を開きます。管理者はプロバイダーごとに直近 24 時間、7 日間、30 日間の支出上限を米ドルで設定できます。全ユーザーがこの上限を共有します。個人の費用枠はプロバイダーをまたいで適用されます。ジョブ履歴を消去しても支出記録は残ります。

**Warn only** は新規ジョブを許可します。**Block new spending** は新規ジョブを受け付ける前に累計費用と予約額を確認します。SimpleTuner は Replicate の予測処理の見込み時間分を予約し、履歴がない場合は 1 分分を予約します。レンタルでは提示料金の 1 分分を予約します。Vast の請求額が届くと、追跡対象の該当期間の見積額を置き換えます。

既定では実行中の処理を継続します。ブロックを有効にした場合、累計支出が上限に達した時点で管理対象の予測をキャンセルするか、インスタンスを停止する設定を別途選べます。学習の進捗が失われることがあります。ストレージ料金は引き続き発生する場合があります。監視にはサーバーの稼働とプロバイダーへのアクセスが必要です。請求の遅れや長時間のジョブによって上限を超えることがあります。

## プールからワーカーを 1 台起動する

どちらのプロバイダーでも **Cloud → Worker Pools → Members** を開けます。最初のプールに名前を付けます。別のプールを作るには **New pool** を選びます。信頼できる Vast.ai ホスト、または Replicate のハードウェア構成とワーカー対応の Advanced Trainer バージョンを選びます。最初のメンバーを追加するとプールがアカウントに保存されます。両プロバイダーを併用できます。起動前に Remote Access に接続し、各プロバイダーの認証情報を設定してください。Replicate では最長 6 時間の予測ジョブが起動します。

プールごとに **Pricing priority** を選択します。変更は自動保存されます。

- **Lowest estimated total**（既定）は時間あたりの基本料金と予想転送料金の合計が低い順です。
- **Most GPU memory per dollar** は全 GPU の合計メモリ容量を時間あたりの見積合計額で割り、値が大きい順に並べます。たとえば 80 GiB で毎時 2 ドルなら 40 GiB·h/ドルとなり、24 GiB で毎時 1 ドルの候補より優先されます。学習速度は処理内容によって異なります。
- **Lowest base rate** は転送料金を除いた時間単価が低い順です。
- **Lowest estimated transfer cost** は予想アップロード・ダウンロード料金の合計が低い順です。Replicate の料金は全額が基本料金です。予想通信量がゼロの場合、すべての候補の推定転送料金はゼロです。

同順位の場合は合計額が低い方を優先します。時間単価の上限の初期値は最も低い見積合計額で、判定には常に転送料金を含めます。より高いオファーを承認するには上限を引き上げます。再試行時にも承認時の優先順位が適用されます。

1. **Compare & start** でプール、GPU 数、GPU ごとの最小 VRAM、最短レンタル時間を選びます。予想通信量を入力すると Vast.ai の通信費を含められます。Replicate には設定済みのハードウェア料金が適用され、最長 6 時間です。
2. **Compare offers** を選び、1 時間あたりの見積額の上限と接続のタイムアウトを設定します。**Start paid worker** で一覧の対象オファーを承認します。試行ごとに料金と空き状況を再確認します。実際の転送費用は変動します。
3. **Launch history** で起動状況を確認します。拒否された場合、優先順位に従って次の承認済み候補を試します。接続がタイムアウトした場合はレンタルの終了を確認し、今回の起動ではそのメンバーを除外します。起動結果が不明な場合は交代を保留します。再試行する前にプロバイダーで確認してください。

**Cancel startup** は次の試行を止め、接続待ちのレンタルを解放します。ダイアログを閉じても処理は続きます。接続後は **Run** を開き、**GPU Workers** でワーカーを選択します。プロバイダーでレンタルを終了します。自動交代は起動時のみです。ホスト固有のボリュームやストレージのみのレンタルには、個別の Vast.ai オファーを選びます。

## Vast.ai で GPU を探す

**Cloud → Vast.ai → Find GPUs** を開き、GPU の台数、GPU ごとの最小 VRAM、最短のレンタル時間を選びます。公式の CUDA 13.2 ワーカーイメージに対応する認証済みオンデマンドホストが表示されます。時間単価の目安は 60 GB のディスクを含むインスタンス全体の料金です。レンタル可能時間はその時点でホストを利用できる残り時間を示します。

**Min download** と **Min upload** で、ダウンロードとアップロードの最低速度をそれぞれ Mbps 単位で指定できます。空欄または 0 にした方向には最低速度を設定しません。起動時にもワーカーが条件を満たすか確認します。プールの検索では、指定した方向の速度を公開していないプロバイダーは除外されます。

インスタンスが受信・送信するデータ量を、それぞれ TiB/時で入力してください。両方向の転送料金が時間あたりの基本料金に加算されます。基本料金を比較するには、両方を 0 にします。

Vast は基本料金が安い順に最大 20 件のオファーを返します。表は最初に時間あたりの見積額順で表示されます。列見出しを選ぶとその列で並べ替え、もう一度選ぶと逆順になります。国フィルターと検索欄を組み合わせると、全ページの結果を絞り込めます。

オファーを展開するとホストとマシンの ID、レンタル期間、ディスクと通信の料金が表示されます。**Add to pool** でホストを保存します。検索前に **Worker pool** を選ぶと、そのプールの Vast.ai ホストだけを検索できます。メンバーは **Worker Pools → Members** で管理します。

複数のページにわたってオファーを選択し、新しいプール名を入力するか既存のプールを選んで **Add selected to pool** をクリックします。表の見出しのチェックボックスで一括選択できるのは現在のページだけです。追加に失敗したオファーはチェックが残るので、そのまま再試行できます。

ワーカーの管理権限がある場合、どちらの操作でも選択した各マシンが手動設定用のワーカーとして **GPU Workers** に登録されます。ダイアログを閉じる前に、新しいトークンをすべてコピーしてください。同じマシンを別のプールに追加すると、自分の既存のワーカーとトークンが再利用されます。どちらの操作でもインスタンスはレンタルされません。

**Instances** には停止中のものを含め、接続先の Vast.ai アカウントでレンタル中のインスタンスが表示されます。**Launch history** はプールから起動したワーカーのみを記録します。オファーやインスタンスで **Ban host** を選ぶか、**Host bans** で既知のホストを選び、理由を入力します。ホストはすべてのプールから削除され、解除するまで検索対象から外れます。既存のレンタルは継続します。

検索にキーは不要です。**Configuration → Test access** で有効なキーを確認します。オファーで **Register GPU worker** を選びます。**Register only** は[手動設定](../../DOCKER.ja.md)用のトークンを作成します。Remote Access に接続し Vast キーを設定すると、有料インスタンスを起動するか、**Deploy storage only** を選んでトレーナーイメージを指定した停止状態のインスタンスをリクエストできます。初回起動時にトレーナーイメージのダウンロードが必要になる場合があります。ストレージと転送は有料です。GPU が利用可能になったら Vast.ai で起動します。ダイアログを開いたままワーカーの接続状況を確認します。ワーカーの準備ができたら **Run** を開き、**GPU Workers** でそのワーカーを選択します。課金を終了するには Vast.ai でインスタンスを破棄します。ワーカーの削除やホストのブロック後もレンタルは継続します。

単独で登録した Vast.ai ワーカーでは、**GPU Workers → Configure Worker → Storage → Image profile** を開きます。**Standard** または **Development** を選び、**Version** を確認して表示された操作を確定します。インスタンスが削除済みなら **Save image** で次回のレンタルに選択を適用できます。SimpleTuner は変更中のジョブ割り当てを一時停止します。手動で停止していた場合はその状態を維持します。接続設定が失われた場合は、インスタンスを停止し、Remote Access に接続してから、起動失敗の通知で **Repair worker** を選びます。トークンの再発行を確認し、準備ができたらジョブを再送信します。Vast.ai がコンテナを再作成する場合があるため、どちらの操作でも事前に接続済みボリュームの外にあるファイルをバックアップしてください。

停止中のワーカーを起動するには **Start paid GPU and run** を選びます。Vast が起動を拒否した場合、SimpleTuner は保留中の GPU リクエストを確認し、Vast が停止を確認するまで停止処理を繰り返します。キューが空になると GPU は停止しますが、ディスクの課金は続きます。

スタンドアロンワーカーの場合、SimpleTuner は Vast がリソースを割り当ててコンテナを読み込むまで最大 15 分間待ちます。Vast がコンテナの稼働を報告してから、ワーカーが接続するまでの制限時間は 5 分です。いずれかの段階で時間切れになると、SimpleTuner は待機中のジョブを失敗扱いにし、停止を要求します。**GPU Workers** では時間単価の下にコンテナの状態が表示されます。Vast が停止を確認するまでワーカーの状態は **stopping** です。

インスタンスを削除した場合、次の有料起動時に保存済みの GPU とディスクの料金上限内で同じマシンを再レンタルできます。以前に登録したワーカーや料金が上がった場合は、新しい見積もりが必要です。通知で GPU 数、イメージ、ボリューム、料金を確認し、**Recreate and run** を選んで上限を承認すると、送信済みのジョブが開始されます。SimpleTuner はレンタル前に料金を再確認します。新しいディスクは空です。保存済みのボリュームは再接続できる状態にしてください。

**GPU Workers** で行を展開すると、接続情報と時間単価が表示されます。Replicate の料金は概算です。単独で登録した停止中の Vast インスタンスで **Delete stopped instance** を選ぶと、ディスクは完全に消去されますが、ワーカーの登録は残ります。別途レンタルしたボリュームの課金は続きます。

Web UI で Vast ワーカーを新規登録すると、既定で **Delete stopped instances** がオンになります。ジョブのキューが空になると、SimpleTuner は停止を要求し、15 分後に削除を予約します。オーケストレーターはワーカーのヘルスチェック時に期限を確認します。新しいジョブを開始すると予約は解除されます。ジョブ間でディスクを残す場合はチェックを外してください。既存の登録に変更はありません。

Vast.ai タブの **Volumes** からボリュームを表示、レンタル、削除できます。サーバーに `VAST_API_KEY` が設定されている場合、SimpleTuner はそのキーを使います。未設定の場合は、Vast.ai タブで保存した個人用キーを使います。**Find GPUs on this host** を押すと、同じ物理ホストの GPU のみ検索します。Vast.ai でインスタンスを借りるときにボリュームをリンクし、`/workspace` にマウントしてください。インスタンスを削除してもボリュームの課金は続きます。

別のホストで再開するには、マニフェストと学習状態を含む完全なチェックポイントを Cloudflare R2 に公開します。`provider: s3`、`region: auto`、非公開バケット、R2 の S3 エンドポイントを指定してください。新しいワーカーにも S3 資格情報を渡し、`resume_from_checkpoint` にチェックポイントの URI を指定します。モデル、データセット設定、学習トポロジーは変更しないでください。

## 重要コンセプト

クラウド学習を使う前に、以下の 3 点を理解してください。

### 1. データの扱い

クラウドジョブを送信すると:

1. **データセットが梱包される** - ローカルデータセット（`type: "local"`）が zip 化され、概要が表示されます
2. **プロバイダへアップロード** - 同意後、zip がクラウドプロバイダへ直接送信されます
3. **学習実行** - モデルは必要なダウンロード後にクラウド GPU で学習されます
4. **データ削除** - 学習後、アップロードデータはプロバイダ側から削除され、モデルが配布されます

**アップロード制限（Replicate）:** パッケージ済みアーカイブは 100 MiB 以下である必要があります。これを超えるアップロードは送信前にブロックされます。

**セキュリティ注記:**
- API トークンはローカルから外に出ません
- 機微なファイル（.env、.git、資格情報）は自動除外
- 各ジョブ送信前にアップロード内容を確認し同意

### 2. 学習済みモデルの受け取り

学習結果のモデルは受け取り先が必要です。以下のいずれかを設定します:

| 宛先 | 設定 | 最適用途 |
|-------------|-------|----------|
| **HuggingFace Hub** | `HF_TOKEN` を設定、Publishing タブで有効化 | 共有・簡単アクセス |
| **ローカルダウンロード** | **Cloud → Replicate → Job updates → Cloudflare Tunnel** | プライバシー・ローカル運用 |
| **S3 ストレージ** | Publishing タブでエンドポイント設定 | チーム共有・アーカイブ |

[Receiving Trained Models](TUTORIAL.md#receiving-trained-models) を参照して段階的に設定してください。

### 3. コストモデル

Replicate は GPU 時間を秒課金します:

| ハードウェア | VRAM | コスト | 典型 LoRA（2000 steps） |
|----------|------|------|---------------------------|
| L40S | 48GB | ~$3.50/hr | $5-15 |

**課金開始** は学習開始時、**課金停止** は完了または失敗時です。

**自己防衛:**
- Cloud 設定で支出上限を設定
- 送信前にコスト見積もりを表示
- 実行中ジョブはいつでもキャンセル可能（使用分のみ課金）

価格と上限は [Costs](REPLICATE.md#costs) を参照してください。

## アーキテクチャ

```
┌─────────────────────────────────────────────────────────────────┐
│                   Web UI (Cloud and Job Queue)                  │
├─────────────────────────────────────────────────────────────────┤
│ Cloud · Providers and spending │  Job Queue · Jobs and runtime  │
└─────────────────────────────────────────────────────────────────┘
                               │
                    ┌──────────┴──────────┐
                    │   Cloud API Routes  │
                    │   /api/cloud/*      │
                    └──────────┬──────────┘
                               │
         ┌─────────────────────┼─────────────────────┐
         │                     │                     │
┌────────▼────────┐   ┌────────▼────────┐   ┌────────▼────────┐
│    JobStore     │   │ Upload Service  │   │    Provider     │
│  (Persistence)  │   │ (Data Packaging)│   │   Clients       │
└─────────────────┘   └─────────────────┘   └─────────────────┘
                                                     │
                             ┌───────────────────────┤
                             │                       │
                   ┌─────────▼─────────┐   ┌─────────▼─────────┐
                   │     Replicate     │   │  SimpleTuner.io   │
                   │    Cog Client     │   │   (Coming Soon)   │
                   └───────────────────┘   └───────────────────┘
```

## 対応プロバイダ

| プロバイダ | ステータス | 機能 |
|----------|--------|----------|
| [Replicate](REPLICATE.md) | Supported | コスト追跡、ライブログ、Webhook |
| [Worker Orchestration](../server/WORKERS.md) | Supported | 自前分散ワーカー、任意 GPU |
| SimpleTuner.io | Coming Soon | SimpleTuner チームによるマネージド学習 |

### Worker Orchestration

複数マシンの分散学習は [Worker Orchestration Guide](../server/WORKERS.md) を参照してください。ワーカーは以下で動作します:

- オンプレ GPU サーバ
- クラウド VM（任意プロバイダ）
- スポットインスタンス（RunPod、Vast.ai、Lambda Labs）

ワーカーは SimpleTuner オーケストレータに登録され、自動でジョブを受け取ります。

## データフロー

### ジョブ送信

1. **設定準備** - 学習設定をシリアライズ
2. **データ梱包** - ローカルデータセット（`type: "local"`）を zip 化
3. **アップロード** - zip を Replicate のファイルホスティングに送信
4. **送信** - クラウドプロバイダへジョブ送信
5. **追跡** - ジョブ状態をポーリングしリアルタイム更新

### 結果受け取り

結果は次の方法で配信されます:

1. **HuggingFace Hub** - 学習済みモデルを HuggingFace にプッシュ
2. **S3 互換ストレージ** - 任意の S3 エンドポイントへアップロード（AWS、MinIO など）
3. **ローカルダウンロード** - SimpleTuner の内蔵 S3 互換エンドポイントでローカル受信

## データプライバシーと同意

クラウドジョブ送信時、SimpleTuner は以下をアップロードする場合があります:

- **学習データセット** - `type: "local"` の画像/ファイル
- **設定** - 学習パラメータ（学習率、モデル設定など）
- **キャプション/メタデータ** - データセットに紐づくテキストファイル

データはクラウドプロバイダ（例: Replicate のファイルホスティング）へ直接アップロードされ、SimpleTuner のサーバを経由しません。

### 同意設定

Cloud タブでアップロード挙動を設定できます:

| 設定 | 挙動 |
|---------|----------|
| **Always Ask** | 各アップロード前に確認ダイアログを表示 |
| **Always Allow** | 信頼されたワークフローでは確認を省略 |
| **Never Upload** | クラウド学習を無効化（ローカルのみ） |

## ローカル S3 エンドポイント

SimpleTuner には学習済みモデル受信用の S3 互換エンドポイントがあります:

```
PUT /api/cloud/storage/{bucket}/{key}
GET /api/cloud/storage/{bucket}/{key}
GET /api/cloud/storage/{bucket}  (list objects)
GET /api/cloud/storage  (list buckets)
```

ファイルは既定で `~/.simpletuner/cloud_outputs/` に保存されます。

資格情報は手動設定できます。設定しない場合、各ジョブごとに一時的な資格情報が自動生成されるため、この方法が推奨です。

これにより「ダウンロードのみ」モードが可能になります:
1. ローカル SimpleTuner への webhook URL を設定
2. SimpleTuner が S3 公開設定を自動構成
3. 学習済みモデルがローカルにアップロードされる

**Cloud → Replicate → Job updates** で **Cloudflare Tunnel** を開き、オーケストレーターのトンネルを接続するか、接続済みのものを選びます。**Use tunnel for Replicate** で公開 URL を保存します。すでに公開している場合は **Public URL** に HTTPS オリジンを入力できます。 アドレスを手動で入力した場合は **Save URL** で反映します。

## 新しいプロバイダの追加

クラウドシステムは拡張性を想定しています。新しいプロバイダを追加するには:

1. `CloudTrainerService` を実装するクライアントクラスを作成:

```python
from .base import CloudTrainerService, CloudJobInfo, CloudJobStatus

class NewProviderClient(CloudTrainerService):
    @property
    def provider_name(self) -> str:
        return "new_provider"

    @property
    def supports_cost_tracking(self) -> bool:
        return True  # or False

    @property
    def supports_live_logs(self) -> bool:
        return True  # or False

    async def validate_credentials(self) -> Dict[str, Any]:
        # Validate API key and return user info
        ...

    async def list_jobs(self, limit: int = 50) -> List[CloudJobInfo]:
        # List recent jobs from the provider
        ...

    async def run_job(self, config, dataloader, ...) -> CloudJobInfo:
        # Submit a new training job
        ...

    async def cancel_job(self, job_id: str) -> bool:
        # Cancel a running job
        ...

    async def get_job_logs(self, job_id: str) -> str:
        # Fetch logs for a job
        ...

    async def get_job_status(self, job_id: str) -> CloudJobInfo:
        # Get current status of a job
        ...
```

2. クラウドルートにプロバイダを登録
3. 新プロバイダ用の UI タブを追加

## ファイルと場所

ジョブ履歴、キュー項目、プロバイダー設定は `<state root>/cloud/jobs.db` にまとめて保存されます。プラットフォームごとの既定値とバックアップ手順は [データベースの場所](OPERATIONS_TUTORIAL.md#database-location) を参照してください。

| パス | 説明 |
|------|-------------|
| `~/.simpletuner/cloud_outputs/` | ローカル S3 エンドポイントの保存先 |

## トラブルシューティング

### "REPLICATE_API_TOKEN not set"

SimpleTuner 起動前に環境変数を設定:

```bash
export REPLICATE_API_TOKEN="r8_..."
simpletuner server
```

### データアップロード失敗

- インターネット接続を確認
- データセットのパスが存在するか確認
- ブラウザコンソールのエラー確認
- クラウドプロバイダのクレジットと権限を確認

### Webhook が結果を受け取らない

- ローカルインスタンスが公開されているか確認
- Webhook URL が正しいか確認
- ファイアウォールの受信設定を確認

## 現在の制限

クラウド学習システムは **単発ジョブ** を想定しています。以下は現時点で未対応です:

### ワークフロー/パイプライン（DAG）

ジョブ依存や多段ワークフロー（あるジョブの出力が別ジョブの入力になる）は未対応です。各ジョブは独立し自己完結しています。

**ワークフローが必要な場合:**
- 外部オーケストレーションツール（Airflow、Prefect、Dagster）を使用
- REST API を使ってパイプラインからジョブを連鎖
- Airflow 統合例は [ENTERPRISE.md](../server/ENTERPRISE.md#external-orchestration-airflow) を参照

### 学習再開

管理対象ワーカーで動くジョブを計画停止する前に、[永続チェックポイントを要求します](../../api/TUTORIAL.md#request-a-durable-worker-checkpoint)。保存成功の通知を待ち、代替ワーカーから完全なチェックポイントを読み取れることを確認します。その URI を `resume_from_checkpoint` に指定し、同じモデル、データセット設定、学習トポロジーで再開します。すでに中断している場合は、中断前に保存した完全なチェックポイントを使います。

Replicate に直接送信したジョブは個別に実行されます。実行が停止した場合は、互換性のある学習設定と次の実行からアクセスできる完全なチェックポイントを指定し、新しいジョブを送信します。自動フェイルオーバーとチェックポイントの自動復元には別途オーケストレーションが必要です。

## 参照

### クラウド学習

- [Cloud Training Tutorial](TUTORIAL.md) - 導入ガイド
- [Replicate Integration](REPLICATE.md) - Replicate 設定
- [Job Queue](../../JOB_QUEUE.md) - ジョブスケジューリングと同時実行
- [Operations Guide](OPERATIONS_TUTORIAL.md) - 本番デプロイ

### マルチユーザー機能（ローカル/クラウド共通）

- [Enterprise Guide](../server/ENTERPRISE.md) - SSO、承認、ガバナンス
- [External Authentication](../server/EXTERNAL_AUTH.md) - OIDC と LDAP 設定
- [Audit Logging](../server/AUDIT.md) - セキュリティイベント監査

### 一般

- [Local API Tutorial](../../api/TUTORIAL.md) - REST API でのローカル学習
- [Datasets Documentation](../../DATALOADER.md) - dataloader 設定理解
