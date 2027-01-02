# ローカル学習メトリクス

外部サービスなしでメトリクスを保存できます。

```json
{"report_to": "simpletuner"}
```

`report_to=simpletuner,wandb` のようにカンマ区切りで指定すると、ローカルトラッカーと外部 tracker を同時に有効にできます。全モデルファミリーで共通に動作し、DDP ではメインプロセスだけが書き込みます。

**Training Runs** では、`report_to: none` のジョブも含め、稼働中のワーカーが報告した進捗を確認できます。ジョブを選ぶと、損失、学習率、スループットをグラフに表示できます。サーバーは、データが届いていれば直近の進捗を 5 秒間隔で保持し、ジョブが長くなるにつれて古いサンプルの間隔を広げます。保存済みのサンプルはサーバーの再起動後も参照できます。レポート、検証メディア、timestep 分布は保存済みの環境出力から参照できます。

## 環境の統合

待機中と実行中のジョブが終了したら、**Environment → Model** で保存済みの環境を 2 つ以上選び、**Merge** を押します。残す名前を選んでください。`default` を含めた場合はその名前が残ります。異なる設定の初期値には、**Not set**（未設定）も含め、最後に更新した環境の値が使われます。別の値を選ぶか **Edit** で編集できます。共通の設定は確認不要です。

**Merge** は WebUI の状態ディレクトリ内の `environment-merges/` に元の設定をバックアップします。一覧には選んだ環境だけが残り、データローダーのパスは変わりません。SimpleTuner は選択した `output_dir` にローカル履歴を統合し、登録済みの検証メディアをコピーしてレポートを再生成します。自分のワーカーの実行履歴はジョブ ID を保持したまま、残した環境に表示されます。

**Save each environment as a version** をオンにすると、環境の作成順を確認できます。**Version history** には、元の各環境の名前と作成日時が新しい順に表示されます。残す環境の統合前の設定も含まれます。各バージョンを比較、復元できます。これらのバージョンを利用するには、`environment-merges/` のローカルバックアップを保管してください。Git や Git Mirror は不要です。既存の Git コミットも履歴に表示されます。

チェックポイントをまとめるには、保存済みの `output_dir` を選んで **Move outputs and checkpoints here** にチェックを入れます。選択しなければ他のファイルは移動しません。移動には、同一ファイルシステムの出力ルート配下にある、互いに独立したローカルディレクトリが必要です。重複する名前には接尾辞が付きます。移動元のメトリクスと検証メディアは元の場所に残ります。

## 出力ファイル

- `training_metrics.jsonl`: step ごとの追記専用スカラー記録
- `training_metrics.json`: 状態、メトリクス名、設定を含むアトミックなマニフェスト
- `validation_media.jsonl`: 検証画像・動画・音声のインデックス
- `timestep_distribution.jsonl`: `log_timestep_distribution` が有効な場合に、グローバルステップごとに記録されるタイムステップのサンプル
- `training_report.html`: サーバーなしで開ける自己完結レポート

再開時は既存履歴へ追記します。HTML は相対メディアパスを使うため、出力ディレクトリと一緒に保存してください。

tracker が system telemetry を標準で収集しない場合、SimpleTuner は CPU、メモリ、ディスク、ネットワーク、GPU の数値メトリクスをその tracker に記録します。WandB はクライアント側で host metrics を収集するため、手動記録の対象外です。

## WebUI と API

**Metrics** の **Training Runs** で step または分単位のスカラー、timestep 分布、step ごとの検証ギャラリー、オフラインレポートを確認できます。**System** の **Machine** で、オーケストレーターまたは閲覧権限のあるワーカーを選択できます。更新済みのワーカーはハートビートで GPU の測定値、CPU 使用率、RAM 使用率を送信します。GPU 履歴はマシンごとに表示されます。古い測定値と未受信の状態は区別して表示されます。

**Training timings** では、記録済みの直近のステップ実時間、平均および各時間窓のステップ処理率、サンプル処理率、推定残り時間を、取得できた項目について表示します。ステップの所要時間、ステップ処理率、推定残り時間には、検証サンプルの生成や検証損失の計算にかかる時間は含まれません。各値には測定したステップが表示されます。ローカル実行は SimpleTuner トラッカーを使用します。マルチノード実行の値はランク 0 からの報告で、GPU ごとの測定ではありません。このパネルは既存のテレメトリーを利用し、プロファイラーを有効にしません。

異なる 2 つの学習ステップで検証サンプルが生成されると、**Median validation interval** に、前回のサンプル生成完了から次の生成完了までの経過時間の中央値が表示されます。プロンプトや出力の数にかかわらず、各ステップを 1 回として数えます。学習を再開すると、集計はリセットされます。

ソースシャードキャッシュを使い、取得統計に対応した Webshart ビルドのリモートデータセットでは、タイミングの下にある **Dataset runtime** を開きます。ランク 0 がセッション内のヒット、ミス、追い出し、理由別のキャッシュ取得時間、最近のシャードの総ダウンロード回数を報告します。**carry over** はアスペクト比バケットのスケジューラーが付ける理由です。キャッシュミスでも、全シャードの代わりに必要な範囲だけを読み込むことがあります。

Prometheus では **Metrics → System** の **Workers** カテゴリを有効にします。`/api/metrics/prometheus` は閲覧できるワーカーの最新のハードウェア測定値と実行中の学習サンプルをエクスポートします。ラベルは `worker_id` と、デバイス用の `gpu_index`、学習用の `job_id` です。時刻のゲージは最後に受信した時点を示します。古いハードウェア測定値は除外されます。

```text
GET /api/metrics/training/runs
GET /api/metrics/training/jobs/{job_id}
GET /api/metrics/training/runs/{environment}?max_points=2000&metric=train_loss
GET /api/metrics/training/runs/{environment}/media/{path}
GET /api/metrics/training/runs/{environment}/report
```

API は設定済み environment の出力だけを参照します。容量を減らすには `validation_image_format=webp` と `validation_image_quality=90` を使います。既定値は PNG です。

JPEG XL で保存するには `validation_image_format=jxl` を設定します。`simpletuner[jxl]` を追加インストールし、`image/jxl` に対応するブラウザーでギャラリーやレポートを表示します。
