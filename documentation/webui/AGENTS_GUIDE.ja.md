# エージェント

SimpleTuner Agents は SimpleTuner サーバー上でコーディングアシスタントを動かします。質問、設定の準備、問題の調査には **Interact** を使います。再利用可能なプロンプトテンプレートを特定の学習ジョブに適用するには **Runs** を使います。手動で実行することも、イベントで起動することもできます。対話のセッション ID と自律実行の実行 ID は別です。

**Interact** またはターミナルのチャットで、ブランチのプッシュとプルリクエストの作成をエージェントに依頼できます。Git リポジトリをチェックアウトし、SimpleTuner を実行するアカウントで Git と GitHub CLI（`gh`）の認証を済ませてください。チャットは保存された認証情報を使用し、サーバーの環境変数 `GH_TOKEN` と `GITHUB_TOKEN` は引き継ぎません。

**Agents → Interact** で GPU ワーカー 1 台のデプロイと登録を依頼し、設定済みの指示ディレクトリにあるプロビジョニングスクリプトを指定します。チャットにはワーカー管理権限が必要です。エージェントは有効期間 10 分の登録ファイルをホストに転送します。ワーカーが直接自分の認証情報と交換し、チャットに接続状態と検出した GPU が表示されます。 [エージェントチャットからの登録](../experimental/server/WORKERS.ja.md#chat-enrollment).

## CLI を設定する { #setup }

サーバーが起動していなければ `simpletuner server` を実行します。コーディング用 CLI をサーバーにインストールし、SimpleTuner を実行するアカウントでサインインします。たとえば Codex のインストールとサインインが済んでいる場合は、次のように設定します。

```bash
simpletuner agents config show
simpletuner agents config set --backend codex --enabled
simpletuner agents interact --metadata
```

`config set` は指定した項目だけを変更します。Agents を有効にしてもテンプレートの自動トリガーは有効になりません。`config set --model MODEL_ID` でモデルを指定します。バックエンドが既定モデルを持つ場合は空欄にできます。Ollama ではモデルの選択が必要で、コーディングツールには Codex CLI を使います。サーバーの Ollama モデルは `simpletuner agents config models` で確認できます。

既定の接続先は `http://localhost:8001` です。リモートサーバーには `SIMPLETUNER_HOST` と `SIMPLETUNER_PORT` を設定します。HTTPS では `SIMPLETUNER_SSL_ENABLED=true` を設定し、`SIMPLETUNER_API_KEY` に管理者 API キーを指定します。バックエンドはサーバーのワークスペースで固有のファイル権限とシェル権限の下で動きます。クライアント側のパスを読めるのは、サーバーからもアクセスできる場合だけです。

## プロンプトを送信する { #prompt }

短い依頼には `--prompt`、長い依頼には `--stdin` を使います。`--json` は `reply`、`session_id`、`revision` を含む結果を標準出力に 1 件返します。進捗は標準エラー出力に出ます。`--env` は**既存**の保存済み環境のコンテキストを指定します。データセットの概要も含めるには `--include-datasets` を追加します。最初のターンでは `--template ID` でテンプレートを背景情報として渡せます。

```bash
simpletuner agents interact --env studio-portraits-sdxl \
  --prompt "保存された学習率はいくつですか。その値の出所も教えてください。" --json

simpletuner agents interact --sessions
simpletuner agents interact --session "$SESSION_ID" --history
simpletuner agents interact --session "$SESSION_ID" --env studio-portraits-sdxl \
  --prompt "保存せず、その値を 0.0001 に変える場合のプレビューを表示してください。"
```

最初の応答または `--sessions` に表示された値を `SESSION_ID` に設定します。保存済み設定を参照する後続のターンでも同じ `--env` を指定します。保留中の学習イベントを待つには `--session "$SESSION_ID" --wait` を使います。学習を止めずに待機だけを解除するには `--session "$SESSION_ID" --cancel-wait` を使います。

## データセットフォルダーから環境を作成する { #dataset-to-environment }

この例では、画像と対応する `.txt` キャプションが入ったフォルダーから SDXL LoRA の環境を作ります。パスとハードウェアは学習プロセスから利用できるものに置き換え、未使用の環境名を選びます。環境がまだ存在しないので `--env` は指定しません。

```bash
simpletuner agents interact --stdin <<'PROMPT'
studio-portraits-sdxl という新しい SimpleTuner 環境を作ってください。
VRAM が 24 GB の CUDA GPU 1 枚で標準の SDXL base LoRA を学習します。
データセットはサーバーの /data/datasets/studio-portraits にあります。

画像、画像サイズ、対応する .txt キャプションを調べてください。
キャプションファイルがある場合は使用し、不足している場合は別の方式を
選ぶ前に確認してください。このバージョンが対応する設定を SDXL ガイドと
データローダーのリファレンスで確認してください。

サーバーが利用中の設定ディレクトリ配下に環境用のサブディレクトリを作り、
完全な config.json と multidatabackend.json を保存してください。
data_backend_config で画像データセットと VAE・テキスト埋め込みキャッシュを
含むデータローダーを参照させます。LoRA、バッチ、学習率、チェックポイント、
検証には控えめな設定を使い、環境専用の出力先を指定してください。

元データの変更、既存環境の上書き、学習の開始は行わないでください。
実行せずにできる検証を行い、保存したファイル、解決されたデータと出力の
パス、確認すべき設定、実施できなかった確認項目を報告してください。
読み取りや保存ができない場合は保存済みとせず、理由と設定案を示してください。
PROMPT
```

追加情報を求められたら、返されたセッション ID で対話を続けるか、ターミナルチャットで開きます。ファイルの草案しか作れなかった場合は、確認してサーバーに保存してください。環境の保存後、ジョブを投入せずに読み込めるか確認します。

```bash
simpletuner jobs submit studio-portraits-sdxl --dry-run
```

使用されるモデル設定、キャプション方式、キャッシュと出力のパス、実行先を確認します。ドライランは保存済み設定を検証し、スケジューリング情報を表示します。データセットを走査したり、バッチがメモリに収まることを確認したりはしません。[SDXL ガイド](../quickstart/SDXL.ja.md)と[データローダーのリファレンス](../DATALOADER.ja.md)も参照してください。

## ターミナルでチャットする { #terminal-chat }

ターミナルでメッセージ指定なしの `simpletuner agents interact` を実行すると TUI が開きます。保存済み環境で始めることも、単発のプロンプトから始めた対話を再開することもできます。

```bash
simpletuner agents interact --env studio-portraits-sdxl --include-datasets
simpletuner agents interact --session "$SESSION_ID"
```

- メッセージを入力して **Enter** を押します。`/help` はコマンドの一覧、`/sessions` は対話の一覧、`/open ID` は対話の再開、`/new` は新規対話です。
- `/envs` で環境を一覧表示し、`/env NAME` で選び、`/datasets on` でデータセットのコンテキストを追加します。`/switch` は現在の対話だけで切り替え提案を適用します。WebUI の選択は変わりません。
- `/fill` でフォームを 1 項目ずつ入力します。データパス欄では `/browse FIELD [PATH]` で許可されたパスを表示し、`/more` で次のページを表示します。
- 別のクライアントで対話を更新した場合は `/reload` を使います。`/quit` または **Ctrl+C** で終了します。

## 学習ジョブで再利用可能なプロンプトを実行する { #autonomous-runs }

テンプレートは自律実行の指示を保持します。この例では手動の診断テンプレートを作ります。一覧と開始コマンドが返す ID を `TEMPLATE_ID`、`JOB_ID`、`RUN_ID` に使います。

```bash
cat > diagnosis.txt <<'PROMPT'
環境 {config_name} の学習ジョブ {job_id} のログを調べてください。
証拠で裏付けられる最初の原因を説明し、確認方法を一つ提案してください。
ファイルの編集、学習の再試行、公開は行わないでください。
PROMPT

simpletuner agents templates create diagnosis.txt --name Diagnosis
simpletuner agents templates list
simpletuner agents runs jobs --env studio-portraits-sdxl
simpletuner agents templates render "$TEMPLATE_ID" --env studio-portraits-sdxl --job "$JOB_ID"
simpletuner agents runs start --template "$TEMPLATE_ID" --job "$JOB_ID"
simpletuner agents runs show "$RUN_ID"
simpletuner agents runs log "$RUN_ID"
```

`templates render` は実行せずに展開後のプロンプトを表示します。プロンプトだけを更新してもメタデータは維持されます。自動イベントとしきい値は `templates triggers` で設定します。特定の失敗を確認済みにするには、`runs show` の `failure_version` を `runs acknowledge "$RUN_ID" --version VERSION` に渡します。
テンプレートの作成と更新には UTF-8 のプロンプトファイルか `templates export` の JSON を使えます。ジョブのコンテキストなしでプレビューするには `--job` を省略します。Agents が無効でもプレビューでき、出力にはサーバーのパスが含まれる場合があります。

## WebUI でエージェントを使う { #webui }

セットアップとチャットの手順は [WebUI チュートリアルのエージェント節](TUTORIAL.ja.md#notification-agents)を参照してください。

- **検証画像。** 画像を扱えるモデルを使います。最初の 4 枚を見たら、次のページをリクエストできます。リモートのチェックポイントを閲覧するには、先頭のワーカーを接続したままにしてください。
- **イベントの待機。** ジョブを指定して、チェックポイントの保存や検証の完了を待つよう依頼できます。同じチャットを開くと結果を確認できます。待機を取り消しても学習は続きます。
- **実行履歴。** **Runs → View log** でツールの出力を確認できます。失敗した実行の詳細を開くと、その更新はすべての管理者に対して既読になります。実行履歴とアーカイブには、それぞれ新しい順に1ページあたり最大10件の実行が表示されます。**Clear history** を選ぶと、完了または失敗した実行が現在の履歴から削除され、そのセッションログと保存済みの出力も完全に削除されます。
- **チャットのタイムアウト。** ツールから更新が届くたびに、90 秒の無通信タイマーがリセットされます。
- **未読の失敗通知。** **Runs** で **Mark all read** を選ぶと、現在の未読通知がすべての管理者に対して既読になります。
