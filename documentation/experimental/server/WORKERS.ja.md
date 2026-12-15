# ワーカーオーケストレーション

SimpleTuner のワーカーオーケストレーションにより、学習ジョブを複数の GPU マシンへ分散できます。ワーカーは中央のオーケストレーターに登録し、リアルタイムでジョブを受け取り、状態を報告します。

## 概要

オーケストレーター/ワーカー構成により、次が可能になります：

- **分散学習** - GPU を持つ任意のマシンでジョブを実行
- **自動検出** - ワーカーが GPU 能力を自己登録
- **リアルタイム配布** - SSE（Server-Sent Events）でジョブ配信
- **混在フリート** - クラウドのエフェメラルワーカーとオンプレ常駐ワーカーを組み合わせ
- **耐障害性** - 孤立したジョブは自動的に再キューされる

## ワーカー種別

| 種別 | ライフサイクル | 用途 |
|------|-----------|----------|
| **Ephemeral** | ジョブ完了後に停止 | クラウドのスポットインスタンス（RunPod, Vast.ai） |
| **Persistent** | ジョブ間もオンライン | オンプレ GPU、予約インスタンス |
| **Peer** | 実行中のジョブに紐付け | 外部で起動した分散学習の別ノードを監視 |

## クイックスタート

### 1. オーケストレーターを起動

中央マシンで SimpleTuner サーバーを起動します：

```bash
simpletuner server --host 0.0.0.0 --port 8001
```

本番環境では SSL を有効化：

```bash
simpletuner server --host 0.0.0.0 --port 8001 --ssl
```

**公開ホスト名を使う場合。** **Manage Users** で管理者アカウントを作成してログインします。Remote Access から Homebrew または APT で `cloudflared` をインストールするか、手動インストールのリンクを開きます。**GPU Workers → Remote access** で Cloudflare のプロビジョニングトークンを入力し、**Find zones and check access** を選択します。DNS ゾーンを選び、未使用のホスト名を入力して接続します。トークンの対象を該当アカウントとゾーンに限定し、Cloudflare Tunnel Edit と DNS Edit を付与します。コネクタートークンは暗号化して保存されます。プロビジョニングトークンの保存は任意です。

**Create a scoped token** のリンクは、R2 バケット、Access アプリケーション、mTLS 証明書、アカウントのサブスクリプション、Logpush ジョブを一覧表示するためのオプション権限も事前選択します。Cloudflare では Logpush ジョブの一覧表示だけでも Logs Edit が必要です。この確認が不要なら、トークンを作成するときにこの権限を外してください。

接続後は、スマートフォンで公開 WebUI を開いたり、新しいワーカーの登録コマンドをコピーしたりできます。この URL で WebUI とイベントストリームを含むワーカー API にアクセスできます。分散学習には引き続き GPU ホスト間のネットワークを使用します。切断するとローカルのコネクターが停止し、トンネルと DNS レコードは再接続用に残ります。

**Check remote access** の **Check Access and routes** で、ブラウザーログインとワーカーストリームへの Cloudflare Access の適用状況を確認できます。**Run connector diagnostics** でトンネルとローカルの接続先を診断します。

### 2. ワーカートークンを作成

**Web UI:** GPU Workers → Add Worker → Create Worker

**API:**

```bash
curl -s -X POST http://localhost:8001/api/admin/workers \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "gpu-worker-1",
    "worker_type": "persistent",
    "labels": {"location": "datacenter-a", "gpu_type": "a100"}
  }'
```

レスポンスにはトークンが含まれます（1 回のみ表示）：

```json
{
  "worker_id": "w_abc123",
  "token": "wt_xxxxxxxxxxxx",
  "connection_command": "simpletuner worker --orchestrator-url https://orchestrator.example.com:8001 --worker-token wt_xxxxxxxxxxxx"
}
```

### エージェントチャットからの登録 { #chat-enrollment }

両方のホストにファイル登録対応版をインストールします。チケットはワーカー上の書き込み可能なディレクトリに非公開ファイル（モード `0600`）として転送します。ダッシュボードには到達可能な HTTPS アドレス、または SSH トンネル経由のループバック HTTP アドレスで接続します。登録後もファイルを保持し、再起動時は同じコマンドを使用します。未使用のチケットが期限切れになった場合はチャットで再発行を依頼してください。

```bash
simpletuner worker --orchestrator-url https://panel.example.com --worker-token-file ./worker.credential
```

### 3. ワーカーを起動

GPU マシン側で実行：

```bash
simpletuner worker \
  --orchestrator-url https://orchestrator.example.com:8001 \
  --worker-token wt_xxxxxxxxxxxx \
  --name gpu-worker-1 \
  --persistent
```

または環境変数で設定：

```bash
export SIMPLETUNER_ORCHESTRATOR_URL=https://orchestrator.example.com:8001
export SIMPLETUNER_WORKER_TOKEN=wt_xxxxxxxxxxxx
export SIMPLETUNER_WORKER_NAME=gpu-worker-1
export SIMPLETUNER_WORKER_PERSISTENT=true

simpletuner worker
```

ワーカーは次を実行します：

1. オーケストレーターに接続
2. GPU 能力を報告（自動検出）
3. ジョブ配信ループに入る
4. 30 秒ごとにハートビート送信

### 4. ワーカーにジョブを送信

トレーナーで環境を選び、**Run** をクリックします。今回だけ割り当てを変更するには、**Change workers for this run** でランク順にホストを選び、**Run on selected workers** をクリックします。

**API:**

```bash
curl -s -X POST http://localhost:8001/api/queue/submit \
  -H "Content-Type: application/json" \
  -d '{
    "config_name": "my-training-config",
    "target": "worker"
  }'
```

ターゲット指定：

| ターゲット | 挙動 |
|--------|----------|
| `worker` | リモートワーカーにのみ配布 |
| `local` | オーケストレーターの GPU で実行 |
| `auto` | ワーカー優先、無ければローカル |

## CLI リファレンス

```
simpletuner worker [OPTIONS]

OPTIONS:
  --orchestrator-url URL   Orchestrator の URL（または SIMPLETUNER_ORCHESTRATOR_URL）
  --worker-token TOKEN     認証トークン（または SIMPLETUNER_WORKER_TOKEN）
  --name NAME              ワーカー名（デフォルト: ホスト名）
  --persistent             ジョブ間もオンライン（デフォルト: ephemeral）
  --max-lifetime DURATION  指定時間でチェックポイントを保存してドレイン（--persistent を含む）
  -v, --verbose            デバッグログ有効化
```

### Ephemeral と Persistent

**Ephemeral（デフォルト）：**
- 学習終了後にキューを確認し、このワーカー向けのジョブがなければ停止します。
- 分単位課金のスポットインスタンスに最適
- オーケストレーターは 1 時間後にオフラインの ephemeral ワーカーをクリーンアップ

**Persistent（`--persistent`）：**
- 新しいジョブを待機して常時オンライン
- 接続が切れても自動再接続
- オンプレ GPU や予約インスタンス向け

### ワーカーの定期再起動 { #scheduled-worker-restarts }

スーパーバイザーが GPU ホストを 6 時間ごとに再起動するなら、ワーカーを `--max-lifetime 5.9h` で起動します。時間は最後に接続した時点ではなく、ワーカープロセスが起動した時点から計測します。このオプションは `--persistent` を含みます。ホストを再起動するのは SimpleTuner ではありません。

学習ジョブの公開設定で、外部の S3 互換ストレージを 1 か所だけ指定します。期限に達するとワーカーは新しいジョブを受け付けず、次に学習ステップが完了した時点でチェックポイントを保存するよう要求します。マニフェストとチェックポイントファイルのアップロードが完了すると学習を一時停止します。スーパーバイザーがワーカーを停止するまでに、アップロード時間を確保してください。同じワーカー認証情報と GPU 選択で新しいプロセスが起動すると、同じジョブが元のデータセット設定のままチェックポイントから再開します。検証済みのチェックポイントがなければ、最初からやり直さずにジョブを失敗として扱います。

1 台のワーカーで実行するジョブに使えます。そのホストで複数の GPU を使う場合も含みます。複数ワーカーの再起動は調整しません。

## ワーカーライフサイクル

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  CONNECTING │ ──▶ │    IDLE     │ ──▶ │    BUSY     │
└─────────────┘     └─────────────┘     └─────────────┘
                           │                   │
                           │                   │
                           ▼                   ▼
                    ┌─────────────┐     ┌─────────────┐
                    │  DRAINING   │     │   OFFLINE   │
                    └─────────────┘     └─────────────┘
```

| ステータス | 説明 |
|--------|-------------|
| `CONNECTING` | 接続中 |
| `IDLE` | ジョブ待機中 |
| `BUSY` | ジョブ実行中 |
| `DRAINING` | オーケストレーターがドレインを要求済み |
| `OFFLINE` | 切断（ハートビートタイムアウト） |

## ヘルスモニタリング

オーケストレーターはワーカーの健全性を監視します：

- **ハートビート間隔:** 30 秒（ワーカー → オーケストレーター）
- **タイムアウトしきい値:** 通常はハートビートが 120 秒なければオフライン。ジョブを実行中の永続ワーカーは 20 分
- **ヘルスチェックループ:** オーケストレーター側で 60 秒ごとに実行

### 障害時の動作

**ジョブ実行中にワーカーがオフライン：**

再接続の猶予は、最後のハートビートとオーケストレーターの復帰または再起動のうち、遅い方から始まります。猶予中もジョブの割り当ては維持されます。学習の失敗が報告された場合はすぐに処理されます。単一ワーカーがオフラインになると、既定ではジョブを1回再投入できます。同じワーカーが学習を続けており、ジョブが保留中で割り当ても変わっていなければ、再接続時に実行中に戻せます。管理対象のマルチノードグループでは、学習中に1台がオフラインになるとジョブは失敗し、残りのワーカーにキャンセル要求が届きます。

**オーケストレーター再起動：**

1. ワーカーが自動再接続
2. 進行中ジョブを報告
3. オーケストレーターが状態を整合して再開

## GPU マッチング

ワーカーは登録時に GPU 能力を報告します：

```json
{
  "name": "gpu-worker-1",
  "gpu_info": {
    "count": 2,
    "name": "NVIDIA A100-SXM4-80GB",
    "vram_gb": 80,
    "accelerator": "cuda"
  }
}
```

ジョブは GPU 要件を指定できます：

```bash
curl -s -X POST http://localhost:8001/api/queue/submit \
  -H "Content-Type: application/json" \
  -d '{
    "config_name": "my-config",
    "target": "worker",
    "worker_labels": {"gpu_type": "a100*"}
  }'
```

スケジューラは次に基づきマッチングします：

1. GPU 数の要件
2. ラベルマッチング（glob パターン対応）
3. ワーカーの空き状況（IDLE）

## 複数のワーカーでジョブを起動する

環境ごとにグループを保存するには、**Hardware** を開きます。案内が表示されたら閉じ、**Worker selection & multi-node setup** でホストを選び、**Move up** と **Move down** でランクを指定します。データと共有出力のパスを確認して **Save** を押します。**Run** は保存済みのホストを使います。**Change workers for this run** で今回だけ変更できます。使用中のホストがあればグループ全体が待機します。利用できないホストは再接続するか置き換えてください。環境のローカルコピーにはグループが引き継がれ、エクスポートにはワーカー ID は含まれません。

ワーカー名、ID、アドレス、GPU、プロバイダー、状態、出力先で一覧を絞り込めます。`H200 busy` のように複数の語を組み合わせることもできます。非表示になったワーカーの選択とランクは維持されます。Vast.ai のオンデマンドワーカーを単独で使うには **Run** を選びます。グループに追加できるか確認するには、ワーカーを接続して **Refresh** をクリックします。

既定では各ワーカー上のデータセットのパスを使います。小規模なローカルデータセットを転送するには、**Review worker launch** で **Local datasets → Copy from this server** を選択します。ワーカーごとの容量を確認し、学習終了後の保存期間を時間または日数で指定します。既定は 1 日です。各ワーカーはメディアと対応する `.txt`、`.caption` ファイルをダウンロードします。その他のパスにはあらかじめアクセスできる必要があります。**Test datasets** は元のパスを検査します。

自分が所有するワーカーのエージェントを更新し、サーバーに設定したデータセットディレクトリ内の非表示ではないサブフォルダーを使ってください。スキャンが完了しない場合やシンボリックリンクがある場合はコピーできません。全ワーカーのダウンロードが完了するまで元のファイルを変更しないでください。再利用すると保存期間がリセットされ、使用中のコピーは保護されます。オフラインのエージェントは再接続時に期限切れのコピーを削除します。レンタルインスタンスを削除すると期限前にコピーが消えることがあります。

事前にデータセットへのアクセスを確認するには、**Hardware → Worker selection & multi-node setup** で1台以上のワーカーを選び、**Test datasets** をクリックします。保存済みの環境設定を使い、画面に表示されたランク順に各ホストをチェックします。データセットへの変更はテスト前に保存してください。**Datasets → Test connection** はオーケストレーターから接続を確認します。

CLI でも `simpletuner workers test-datasets ENV WORKER_ID [WORKER_ID ...]` を実行できます。スクリプト向けには `--format json` を付けます。失敗したホストや利用できないホストがある場合、終了コードは 0 以外になります。ワーカーは管理されたデータセット設定があればそのスナップショットを使い、それ以外はワーカー上のデータセット設定を読み込みます。データソースへのアクセスとローカルキャッシュの権限を確認します。キャッシュがまだなければ、最も近い既存の親ディレクトリを調べます。リモートキャッシュの書き込み権限は、読み取り専用のテストでは確認できないことがあります。このテストで学習が開始されたり、ローカルのキャッシュディレクトリが作成されたりすることはありません。

チェックにはトレーナーと同じデータセットのプレースホルダーと既定のキャッシュディレクトリが使われます。分散実行時は各ワーカーが自身の全 GPU ランクのパスを確認します。分散実行のトポロジーが決まらない場合も通常のパスを確認でき、分散ランクを必要とするパスには「unavailable」と表示されます。

全ホストが空いているときに **Test group** を押すと、選択した GPU 間で NCCL の全リデュースを実行し、ホストごとの結果をランク順に表示します。表示されているアドレスとポートを使い、モデルは読み込みません。

**Run** でホストをマシンランクの順に選択します。最初のホストがランク 0 になります。すべてのホストが空くとジョブが開始されます。各ホストで使用する GPU 数は、グループ内で最も少ないホストに合わせます。Training Progress には同じジョブのワーカーがランク順に表示されます。

既定では、すべてのワーカーで同じ GPU モデルを使用します。H100 と H200 などの異なる CUDA モデルを組み合わせるには **Allow mixed GPU models** を選びます。環境の設定として **Hardware** で保存するか、今回の実行に限って **Run** で選択します。GPU ごとのバッチサイズは最もメモリの少ないデバイスに合わせ、**Test group** で NCCL の接続を確認してください。

各ホストで最新版のワーカーエージェントを使用してください。ホスト間で通信でき、ランク 0 のホスト名を解決できる必要があります。エージェントを起動する前に `SIMPLETUNER_WORKER_ADDRESS` で到達可能なホスト名または IP を指定できます。分散バックエンドに必要な通信と、ランク 0 の `main_process_port`（既定値 29500）を許可します。全ホストからデータセットのパスにアクセスできることを確認してください。DDP でノードローカルに保存すると、ランク0が完全なチェックポイントを集約します。同じ構成で再開する前に各ノードの `output_dir` にコピーしてください。FSDP と DeepSpeed の分割チェックポイントには共有ストレージが必要です。 [DDP / FSDP / DeepSpeed](../../DISTRIBUTED.ja.md)

**GPU Workers** でランク 0 に使うホストの **Configure Worker** を開き、ほかのワーカーから到達できるホスト名または IP アドレスを入力します。オーケストレーターはこのアドレスを保存し、次回以降のグループテストやマルチノード実行で使用します。欄を空にして保存すると、エージェントが報告するアドレスに戻ります。

**Training GPU IDs** で、ワーカーに使用させる順にデバイスを選択します。ID はそのエージェントから見える CUDA デバイスの番号です。選択をすべて解除するとワーカーの既定値に戻ります。グループ内のプロセス数は全ホストで共通で、最も少ないホストの台数分だけ、割り当てた GPU を先頭から使います。**Hardware** でリモートワーカーを選んだ場合は、**GPU Workers** で各ワーカーの割り当てを変更します。

**Configure Worker** の **GPU circuit breaker** で、そのワーカーの次回以降の起動時に使うソフトウェアのサーキットブレーカーを設定します。既定では有効で、ハードウェアのスローダウンを一度検出すると作動します。**Consecutive hardware slowdown polls** を増やすと、同じ GPU から 5 秒間隔で連続した `hw_slowdown` の検出が必要になります。有効時は、電力ブレーキ、ECC エラーのしきい値、シャットダウン温度に近い状態を一度検出しただけでも作動します。最新のワーカーエージェントを使用してください。

**Remove worker** ボタンを押すと、そのワーカーを使用している保存済みの環境や実行中のトレーニングジョブを確認できます。割り当てがなければ、確認のチェックボックスをオンにします。環境やジョブが表示された場合は内容を確認し、大文字で **DELETE** と入力します。ワーカーを削除するとトレーニングが中断することがあります。表示された環境を再起動する前に、ワーカーの選択を更新してください。

**Checkpoints** タブはアクティブな学習環境に自動で切り替わります。リモート実行では、リードワーカー（複数ノードではランク 0）の出力ディレクトリにあるチェックポイントがカードに表示されます。実行中のジョブがあればそれを使い、なければその環境で最後に開始したジョブを使います。閲覧にはリードエージェントの接続が必要です。ジョブ設定と出力ディレクトリがワーカーに残っていれば、終了後も閲覧できます。

Easy Mode と詳細フォームの再開セレクターは、**Checkpoints** タブと同じ取得元を使います。学習を始める前に、そのチェックポイントにアクセスできるワーカーまたは共有出力ディレクトリを選んでください。選択操作でファイルはコピーされません。特定の実行を確認するには、`GET /api/checkpoints` に `environment` と対象の `job_id` を渡します。ローカルジョブとワーカージョブでは、一覧はジョブの記録済み出力ディレクトリを対象とします。このディレクトリを別の実行と共有している場合があります。

オーケストレーターは、資格情報のフィールドと URL の認証情報を除いてリードワーカーのデータセット設定を保存します。**Job Queue** で終了済みのワーカージョブを選び、**Dataset configuration** を開くと、ワーカーの切断後もスナップショットを確認できます。スナップショットのない過去のジョブでは、起動時に同梱したデータセット設定がある場合に表示します。実行終了後やローカルコピーを有効にした場合、データセットエディターはローカル設定を使います。

ワーカーのメトリクス履歴には各ジョブの最新の割り当てについて最大 720 件を保持し、最近のデータを残しながら古いデータを間引きます。オーケストレーターは最初のサンプルを保存し、学習中は最短 30 秒おきに更新を保存します。ワーカーから完了・失敗・キャンセルの報告を受けたときに、残りのサンプルも保存します。サーバーが予期せず停止すると、直近の未保存サンプルが失われる場合があります。Metrics タブには履歴のあるワーカー実行を最大 100 件表示します。ジョブの履歴はジョブレコードが削除されるまで参照できます。


## 分散ジョブの別ノードを監視する

ジョブの割り当て後、追加のノードごとにピアトークンを作成します。オーケストレーターのジョブキューに表示されるジョブ ID を使い、返された接続コマンドをそのノードで実行します。各ピアは Workers に表示され、自身の GPU 指標を報告します。ジョブの制御と学習の進捗報告は元のワーカーが担当します。ピアを削除すると、そのノードの監視が終了します。

```bash
curl -s -X POST http://localhost:8001/api/admin/workers \
  -H "Content-Type: application/json" \
  -d '{"name":"node-2","worker_type":"peer","job_id":"<job-id>"}'
```

## ラベル

ラベルにより柔軟なワーカー選択が可能です：

**ワーカー作成時にラベルを付与：**

```bash
curl -s -X POST http://localhost:8001/api/admin/workers \
  -H "Content-Type: application/json" \
  -d '{
    "name": "worker-1",
    "labels": {
      "location": "us-west",
      "gpu_type": "a100",
      "team": "nlp"
    }
  }'
```

**ラベルでワーカーを選択：**

```bash
# team=nlp のワーカーをマッチ
curl -s -X POST http://localhost:8001/api/queue/submit \
  -d '{"config_name": "my-config", "worker_labels": {"team": "nlp"}}'

# gpu_type が "a100" で始まるワーカーをマッチ
curl -s -X POST http://localhost:8001/api/queue/submit \
  -d '{"config_name": "my-config", "worker_labels": {"gpu_type": "a100*"}}'
```

## 管理操作

### ワーカー一覧

```bash
curl -s http://localhost:8001/api/admin/workers | jq
```

レスポンス：

```json
{
  "workers": [
    {
      "worker_id": "w_abc123",
      "name": "gpu-worker-1",
      "status": "idle",
      "worker_type": "persistent",
      "gpu_info": {"count": 2, "name": "A100"},
      "labels": {"location": "datacenter-a"},
      "provider": null,
      "current_job_id": null,
      "created_at": "2024-01-15T10:00:00Z",
      "connected_at": "2024-01-15T10:01:00Z",
      "connected": true,
      "last_heartbeat": "2024-01-15T10:30:00Z"
    }
  ],
  "total": 1
}
```

### ワーカーのドレイン

このワーカーにドレインを要求します。

```bash
curl -s -X POST http://localhost:8001/api/admin/workers/w_abc123/drain
```

ドレイン中は実行中のジョブが完了するまで待ち、新規の単独・グループ割り当てを停止します。ハートビート、再接続、オーケストレーターの再起動後も停止状態を保持します。GPU Workers の **Resume scheduling** または以下のコマンドで再開します。接続中でアイドル状態のホストが割り当て対象に戻ります。

```bash
simpletuner workers drain WORKER_ID
simpletuner workers resume WORKER_ID
```

一覧に表示されたワーカー ID を使用します。コマンドの指定順がマシンランクになります。この選択は今回の実行だけに適用され、環境に保存したグループは保持されます。

```bash
simpletuner workers list
simpletuner workers configure WORKER_A --address gpu-a.internal --gpu-ids 0 1
simpletuner workers test-group WORKER_A WORKER_B
simpletuner jobs submit ENV --worker WORKER_A --worker WORKER_B --dry-run
simpletuner jobs submit ENV --worker WORKER_A --worker WORKER_B
```

### ワーカーのソースを更新する { #update-a-workers-source }

**GPU Workers** では、ワーカーとオーケストレーターのソースに未コミットの変更がなく、Git ツリーが同じなら、マージでコミット ID が異なっても **Up to date** と表示されます。**Needs update** は、ワーカーが内容の異なる古いコミットまたは古いリリースを使用しているか、接続中のワーカーがチェックポイントギャラリーに対応していないことを示します。表示にカーソルを合わせると比較の詳細を確認できます。**Different build** は、新しいコミットや分岐したブランチの場合にも表示されます。オフラインでは最後の報告が表示されます。更新する場合は実行中のジョブが終わってからインストールを更新し、ワーカーを再起動してください。再接続後に表示が更新されます。

自分で管理する永続ワーカーでは、`SIMPLETUNER_WORKER_UPDATE_CHECKOUT` に、そのワーカー専用の変更のない Git チェックアウトを指定します。そのディレクトリから `python -m pip install -e .` を実行してワーカーの Python 環境に SimpleTuner をインストールし、永続モードで起動します。オーケストレーターのワーカー管理者が `origin` のコードを選ぶことを信頼できる場合にのみ有効にしてください。

`admin.workers` 権限を持つ管理者は次のコマンドを実行できます。

```bash
simpletuner workers update WORKER_ID --branch BRANCH --expected-revision FULL_SHA
simpletuner workers revision WORKER_ID
```

更新要求はアイドル状態のワーカーへの新規割り当てを停止し、`origin` 上の指定ブランチの先端が期待したコミットと完全に一致することを確認します。そのコミットを指すローカルブランチに切り替えます。既存のブランチはファストフォワードできる場合にのみ更新し、同じ Python コマンドでワーカープロセスを置き換えます。依存関係はインストールしません。未保存の変更やアクティブな割り当てがある場合、または対象ブランチにローカルにしかないコミットがあるか別のワークツリーで使われている場合は拒否します。成功・失敗にかかわらず、新規割り当ては停止したままです。

`simpletuner workers resume WORKER_ID` で割り当てを再開する前に、`revision` が期待する SHA と一致し、`connected` が true で、`session_id` が更新要求で返された値と異なることを確認してください。Git チェックアウトが更新されただけでは、新しいプロセスの起動は確認できません。

### トークンのローテーション

ワーカーの認証トークンを再生成：

```bash
curl -s -X POST http://localhost:8001/api/admin/workers/w_abc123/token
```

古いトークンは即時無効化されます。ワーカー側も新しいトークンに更新してください。

### ワーカー削除

```bash
curl -s -X DELETE http://localhost:8001/api/admin/workers/w_abc123
```

学習ジョブを割り当てたワーカーは、強制削除する場合を除き、完了を待って削除します。監視用ピアはジョブ中でも削除できます。

## セキュリティ

### トークン認証

- ワーカーは `X-Worker-Token` ヘッダーで認証
- トークンは保存前に SHA-256 ハッシュ化
- 作成・ローテーション時の応答にエージェント登録用の平文トークンが含まれます。
- 定期的にトークンをローテーション

### ネットワークセキュリティ

本番環境では：

1. `--ssl` を使うか、リバースプロキシで TLS を終端
2. ワーカー登録を信頼ネットワークに限定
3. `/api/workers/*` へのアクセスをファイアウォールで制限

### 監査ログ

すべてのワーカー操作はログに記録されます：

- 登録試行（成功/失敗）
- ジョブ配布イベント
- ステータス遷移
- トークンローテーション
- 管理操作

ログの確認は [Audit Guide](AUDIT.md) を参照してください。

## トラブルシューティング

### ワーカーが接続できない

**"Connection refused"**
- オーケストレーターの URL とポートを確認
- ファイアウォールの受信許可を確認
- `--host 0.0.0.0` で起動しているか確認

**"Invalid token"**
- トークンがローテーションされている可能性
- トークン文字列の空白を確認

**"SSL certificate verify failed"**
- ワーカーの `SSL_CERT_FILE` にオーケストレーターの証明書を検証できる CA バンドルのパスを設定します。

### ワーカーが予期せずオフラインになる

**ハートビートが届かない**
- ワーカーとオーケストレーターのネットワーク安定性を確認
- ワーカーのリソース枯渇（CPU/メモリ）を確認

**プロセスクラッシュ**
- ワーカーログに Python 例外がないか確認
- GPU ドライバの動作確認（`nvidia-smi`）
- 学習用ディスク容量を確認

### ジョブがワーカーに配布されない

**アイドルワーカーがいない**
- 管理パネルでステータス確認
- ワーカーが接続済みで IDLE か確認
- ジョブとワーカーのラベルが一致しているか確認

**GPU 要件が合わない**
- ジョブがワーカーの GPU 数を超えている
- 学習設定の `--num_processes` を調整

## API リファレンス

### ワーカー向けエンドポイント（Worker → Orchestrator）

| エンドポイント | メソッド | 説明 |
|----------|--------|-------------|
| `/api/workers/register` | POST | 登録と能力報告 |
| `/api/workers/stream` | GET | ジョブ配信の SSE ストリーム |
| `/api/workers/heartbeat` | POST | 定期 keepalive |
| `/api/workers/queue?worker_id={id}` | GET | 一時ワーカーがキュー内のジョブを待つ必要があるかを確認 |
| `/api/workers/job/{id}/status` | POST | ジョブ進捗の報告 |
| `/api/workers/job/{id}/validation` | POST | 検証結果を送信 |
| `/api/workers/job/{id}/datasets` | POST | ジョブのデータセット設定を報告 |
| `/api/workers/job/{id}/dataset-copy` | GET | 実行中のジョブに承認されたデータセットファイルをダウンロード |

### 管理エンドポイント（`admin.workers` 権限が必要）

| エンドポイント | メソッド | 説明 |
|----------|--------|-------------|
| `/api/admin/workers` | GET | 全ワーカー一覧 |
| `/api/admin/workers` | POST | ワーカートークン作成 |
| `/api/admin/workers/{id}` | PATCH | `gpu_ids` または `distributed_address_override` を設定 |
| `/api/admin/workers/{id}` | DELETE | ワーカー削除 |
| `/api/admin/workers/{id}/drain` | POST | ワーカーをドレイン |
| `/api/admin/workers/{id}/resume` | POST | ワーカーへのジョブ割り当てを再開 |
| `/api/admin/workers/{id}/token` | POST | トークンローテーション |

## 関連資料

- [Enterprise Guide](ENTERPRISE.md) - SSO、クォータ、承認ワークフロー
- [Job Queue](../../JOB_QUEUE.md) - キューのスケジューリングと優先度
- [Cloud Training](../cloud/README.md) - クラウドプロバイダー連携
- [API Tutorial](../../api/TUTORIAL.md) - REST API によるローカル学習
