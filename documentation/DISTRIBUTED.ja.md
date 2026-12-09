# 分散学習（マルチノード）

このドキュメントには、SimpleTuner で 4x 8xH100 クラスターを構成するためのメモ*を記載しています。

> *このガイドはエンドツーエンドのインストール手順ではありません。代わりに、[INSTALL](INSTALL.md) ドキュメントまたは [クイックスタート](QUICKSTART.md) に従う際の考慮事項をまとめています。

## ストレージバックエンド

マルチノード DDP は各ノードのローカルディスクにもチェックポイントを保存できます。ランク 0 が各ランク固有のファイルを集め、自身の `output_dir` に完全なチェックポイントを作成します。同じトポロジーで学習を再開する前に、そのチェックポイントのディレクトリ全体を各ノードの `output_dir` にコピーしてください。FSDP および DeepSpeed のシャード化されたチェックポイントには共有ストレージが必要です。

VAE 潜在表現を事前計算する場合は、各データセットの `cache_dir_vae` をすべてのランクから読み取れるようにしてください。デフォルトでは `output_dir` の配下に保存されます。カスタムパスには、NFS などの共有ストレージ、または `image_embeds` で設定した S3 などの共有キャッシュバックエンドを使用してください。`vae_cache_ondemand` を有効にすると、各ランクが学習中に必要な潜在表現をエンコードします。

テキスト埋め込みや条件画像埋め込みの事前計算キャッシュを有効にした場合も、すべてのランクから読み取れるストレージが必要です。


### Ubuntu NFS の例

最小限のストレージ例として、まずはこれで動作を確認できます。

#### チェックポイントを書き出す「master」ノード

**1. NFS サーバパッケージをインストール**

```bash
sudo apt update
sudo apt install nfs-kernel-server
```

**2. NFS のエクスポートを設定**

共有ディレクトリを定義するために exports ファイルを編集します:

```bash
sudo nano /etc/exports
```

ファイル末尾に次を追加します（`slave_ip` はスレーブの実 IP に置換）:

```
~/simpletuner/output slave_ip(rw,sync,no_subtree_check)
```

*複数スレーブやサブネット全体を許可する場合は次を使用できます:*

```
~/simpletuner/output subnet_ip/24(rw,sync,no_subtree_check)
```

**3. 共有ディレクトリをエクスポート**

```bash
sudo exportfs -a
```

**4. NFS サーバを再起動**

```bash
sudo systemctl restart nfs-kernel-server
```

**5. NFS サーバの状態を確認**

```bash
sudo systemctl status nfs-kernel-server
```

---

#### オプティマイザや各種状態を送信するスレーブノード

**1. NFS クライアントパッケージをインストール**

```bash
sudo apt update
sudo apt install nfs-common
```

**2. マウントポイントディレクトリを作成**

ディレクトリが存在することを確認します（通常はセットアップにより既に存在します）:

```bash
sudo mkdir -p ~/simpletuner/output
```

*注記:* 既存データがある場合はバックアップしてください。マウントすると既存内容は見えなくなります。

**3. NFS 共有をマウント**

マスターの共有ディレクトリをスレーブのローカルディレクトリにマウントします（`master_ip` はマスターの IP に置換）:

```bash
sudo mount master_ip:~/simpletuner/output ~/simpletuner/output
```

**4. マウントを確認**

```bash
mount | grep ~/simpletuner/output
```

**5. 書き込み権限をテスト**

書き込み権限があることを確認するためにテストファイルを作成します:

```bash
touch ~/simpletuner/output/test_file_from_slave.txt
```

その後、マスター側で `~/simpletuner/output` にファイルが見えることを確認します。

**6. マウントを永続化**

再起動後もマウントを保持するために `/etc/fstab` に追加します:

```bash
sudo nano /etc/fstab
```

末尾に次の行を追加します:

```
master_ip:~/simpletuner/output ~/simpletuner/output nfs defaults 0 0
```

---

#### **追加の考慮事項:**

- **ユーザー権限:** `ubuntu` ユーザーの UID/GID が両マシンで一致することを確認してください。`id ubuntu` で確認できます。

- **ファイアウォール設定:** ファイアウォールが有効な場合は NFS 通信を許可してください。マスターで次を実行します:

  ```bash
  sudo ufw allow from slave_ip to any port nfs
  ```

- **時刻同期:** 分散環境では時刻同期が重要です。`ntp` または `systemd-timesyncd` を使用してください。

- **DeepSpeed チェックポイントのテスト:** 小規模な DeepSpeed ジョブで、チェックポイントがマスターのディレクトリに正しく書き込まれることを確認してください。


## データローダ設定

非常に大規模なデータセットは効率的な管理が課題になります。SimpleTuner はデータセットを各ノードに自動シャーディングし、クラスター内のすべての GPU に前処理を分散しつつ、非同期キューとスレッドでスループットを維持します。

### マルチ GPU 学習におけるデータセットサイズ

複数 GPU または複数ノードで学習する場合、データセットは **実効バッチサイズ** を満たすサンプル数が必要です:

```
effective_batch_size = train_batch_size × num_gpus × gradient_accumulation_steps
```

**計算例:**

| 構成 | 計算 | 実効バッチサイズ |
|--------------|-------------|---------------------|
| 1 ノード、8 GPU、batch_size=4、grad_accum=1 | 4 × 8 × 1 | 32 サンプル |
| 2 ノード、16 GPU、batch_size=8、grad_accum=2 | 8 × 16 × 2 | 256 サンプル |
| 4 ノード、32 GPU、batch_size=8、grad_accum=1 | 8 × 32 × 1 | 256 サンプル |

各アスペクト比バケットには（`repeats` を考慮して）この数以上のサンプルが必要で、満たさない場合は詳細なエラーメッセージとともに学習が失敗します。

#### 小さなデータセットの解決策

データセットが実効バッチサイズより小さい場合:

1. **バッチサイズを下げる** - `train_batch_size` を下げてメモリ要件を削減
2. **GPU 数を減らす** - 使用 GPU を減らす（学習は遅くなります）
3. **repeats を増やす** - [データローダ設定](DATALOADER.md#repeats) の `repeats` を設定
4. **自動オーバーサブスクリプション** - `--allow_dataset_oversubscription` を使って repeats を自動調整

`--allow_dataset_oversubscription` フラグ（[OPTIONS.md](OPTIONS.md#--allow_dataset_oversubscription) 参照）は最小必要 repeats を自動計算して適用するため、プロトタイプや小規模データセットの実験に最適です。

音声のみの学習でも、長さ別の各バケットをデータ並列ランクに分配します。同じレプリカ内のコンテキスト並列ランクは担当分を共有します。VAE の準備中にサンプルが学習インデックスから除外された場合は、次のサンプリングの前に保存済みのサンプルを再分配します。

インデックス作成済みの Webshart Parquet キャプチャでネイティブサンプリングを使うと、各ランクは準備済みの採用サンプルのビューを開き、参照をバッチ単位で読み取ります。対応する画像クロップの幾何情報はシャードごとにディスクへキャッシュされます。このキャッシュは利用するランクがアクセスできる場所に置き、ソースオブジェクトとマニフェストを固定してください。チェックポイントから再開するときは、データセットのルール、シード、サンプリングポリシー、ランク数、バッチサイズ、勾配累積設定を揃えます。プリフェッチはバッチを一時保持し、チェックポイントは学習が消費したバッチを記録します。

順次 `shard_local` では、データ並列ランクが同じシャードウィンドウを処理し、それぞれがバッチの担当分を読み取ります。ネイティブサンプラーは未完了のアスペクト比バケットを次のウィンドウに持ち越します。再開時は保存されたウィンドウを開き、最後に消費したバッチの続きから読み取ります。

### 画像スキャン/ディスカバリが遅い場合

**discovery** バックエンドは現在、アスペクトバケットの収集を 1 ノードに制限しています。非常に大規模なデータセットでは、各画像の幾何情報取得のためにストレージから読み込む必要があるため、**非常に**時間がかかります。

この問題を回避するには、[parquet metadata_backend](DATALOADER.md#parquet-caption-strategy-json-lines-datasets) を使用してください。利用可能な任意の方法で事前処理できるようになります。リンク先のセクションにあるとおり、parquet テーブルには `filename`、`width`、`height`、`caption` 列が含まれ、データを効率よくバケットに分類できます。


### Webshart のキャッシュと起動時の調整 { #webshart-cache-and-startup }

各ワーカーのローカル SSD または NVMe に、再起動後も残るキャッシュを置きます。Webshart のカタログ、キャプションのメタデータ、画像の幾何情報、ダウンロード済みシャードをここに保存します。同じ物理シャードを再利用するランクは、ホスト内でデータセットごとのディレクトリを共有できます。チェックポイントは分散ジョブの共有ストレージに置きます。H200 の DataComp は順次ウィンドウを共有し、一部のデータセットはランクごとに別のシャードを割り当てました。単一ホストの L40S では、画像編集のペアを含む大半のデータセットで順次ウィンドウを共有しました。

#### インデックス済みデータセットをオンデマンドで読み込む

各ワーカーに同じ Webshart ビルドをインストールします。画像の寸法とキャプションが収録されたインデックスを用意します。TAR では `source` に画像シャードの場所、`metadata` に対応する Webshart インデックスを指定します。画像を内包する Parquet では `"format": "parquet"` を使い、`source` に Hub データセットまたは S3 のプレフィックスを指定します。キャプチャに別のマニフェストがあれば `webshart.manifest` に指定し、列名が異なれば `webshart.columns` で対応づけます。アクセス制限のある Hub データには `HF_TOKEN`、S3 エンドポイントには `AWS_PROFILE` など、各ワーカーに認証情報を設定します。データソースの詳細は[データローダのリファレンス](DATALOADER.md#webshart-datasets)を参照してください。

各ワーカーの環境変数 `WEBSHART_CACHE_ROOT` に、`/mnt/nvme/webshart` などのローカルキャッシュの場所を指定します。次の `multidatabackend.json` は、Hub 上の TAR と別に用意したメタデータインデックスを使う例です。リポジトリ ID を置き換え、シャードに合わせて容量を設定してください。特定のフィールドを使う場合は `webshart.caption_key` を指定します。構造化プロンプトなら `json_label` が一例です。

```json
[
  {
    "id": "training-images",
    "type": "webshart",
    "dataset_type": "image",
    "source": "your-org/image-shards",
    "metadata": "your-org/image-shard-index",
    "metadata_backend": "webshart",
    "caption_strategy": "webshart",
    "resolution": 512,
    "resolution_type": "pixel_area",
    "crop": false,
    "vae_cache_disable": true,
    "text_embeds": "online-text",
    "webshart": {
      "format": "tar",
      "cache_dir": "{env:WEBSHART_CACHE_ROOT}/training-images",
      "sampling_policy": "shard_local",
      "sampling_order": "sequential",
      "shard_cache_gb": 128,
      "parallel_downloads": 4
    }
  },
  {
    "id": "online-text",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "{env:WEBSHART_CACHE_ROOT}/online-text",
    "text_cache_encode_only": true
  }
]
```

学習設定で正の `max_train_steps` と `data_backend_sampling: "uniform"` を指定すると、対象の画像データセットは初回起動時からシャードウィンドウ単位で準備できます。上のテキストバックエンドは選ばれたバッチだけをエンコードします。潜在空間モデルでは `vae_cache_disable` で VAE もオンデマンドにできます。ピクセル空間モデルは画像のピクセルを直接使います。オンラインでエンコードすると起動時の処理と成果物の容量を減らせますが、学習中の計算量とメモリ使用量が増えます。

起動ログで `Preparing Webshart geometry as training opens shard windows` を確認します。学習側はカタログを開き、通過するウィンドウのメタデータを読み込みます。データセットの自動重み付け、データセットを使った検証、一部のペア付きデータセットなど、全体のビューが必要な設定ではインデックスを準備します。互換性のある準備済みインデックスは再利用できます。初回起動ではアスペクト比の検出を有効にしてください。再開時は、ソースのスナップショット、サンプリング設定、ランク構成、バッチサイズを維持します。 ウィンドウ単位で準備するには `max_num_samples` を未指定にします。データセット全体を参照せず検証する場合は、`validation_using_datasets` の代わりに `validation_prompt_library` を使います。 カタログに物理行数があれば、厳密なエポック制限でもウィンドウを使用できます。[サンプリングの条件](DATALOADER.ja.md#webshart-datasets)を参照してください。

#### ディスクキャッシュと先読みの容量を別々に決める

1. **ホストごとの需要を見積もる。** 圧縮後のシャードサイズをマニフェストまたはオブジェクト一覧から取得します。順次 `shard_local` では、ランクが同じウィンドウの別々の部分を読みます。`rank_shard_local` では、ホスト内のデータ並列ランクに割り当てられたシャードの和集合を数えます。この方式はデータ並列ランクごとに最低 1 シャードが必要です。まずホスト内でディレクトリを共有します。`{global_rank}` やランクごとに独立したシャード順を使う場合は、キャッシュごとに容量を見積もり、重複ダウンロードも計上します。
2. **再利用する範囲に合わせる。** 割り当て分が収まる場合はキャッシュに保持します。H200 の Photo Aesthetics はホストごとに 87〜95 GiB だったため、96 GiB を割り当てました。全体が収まらない場合は、現在のウィンドウ、持ち越したアスペクト比バケット、次のウィンドウに必要なシャードを重複なく合計します。バイト数を `1024^3` で割ると GiB になります。ノード内のキャッシュディレクトリごとの上限を合計し、ロック中のシャード、一時ダウンロード、カタログと幾何情報、再パックした Parquet、同じディスク上のチェックポイント向けに空きを残します。
3. **先読みの上限を設定する。** ワーカー環境の `SIMPLETUNER_WEBSHART_PREFILL_GIB` は、各 Webshart データセットの先読みの追加分を `webshart.shard_cache_gb` と別に制限します。`0` でも、現在のウィンドウが収まるなら先読みできます。L40S では DALL·E の大きい順に 3 つの TAR を合計すると約 28.2 GiB でした。128 GiB のディスクキャッシュ内で 29 GiB を先読み用に確保し、現在、持ち越し、次のシャードをカバーしました。実測値を基に調整してください。次のシャードが必要になる前に届くよう `parallel_downloads` や、バックグラウンドのダウンロード専用の `SIMPLETUNER_WEBSHART_PREFILL_DOWNLOADS` を調整します。同時ダウンロードを増やすと、学習中の読み込みと帯域を取り合い、一時ファイルの容量も増えます。バイト単位の制限には `sequential_prefill(max_bytes=...)` 対応の Webshart ビルドが必要です。
4. **キャッシュが空の場合と温まった場合を比較する。** データセットごとのキャッシュ増減、リモート転送量、最も遅いランクのバッチ時間を確認します。`SIMPLETUNER_LOG_LEVEL=DEBUG` で、シャード数、シャードのリース取得待ち、画像読み込み時間を確認できます。キャッシュの増加量には直接の範囲読み込みは含まれません。温まった状態でも同じシャードを繰り返し取得する場合は、キャッシュを増やす前に、バッチが参照するシャード数や先読み量を減らします。両方の学習で LAION だけを 512 px の正方形センタークロップに切り替えた結果、観測した各バッチは 1 シャードに収まりました。元の構図が切れてもよい場合に使える手段です。

シャード全体をキャッシュすると、再利用するバッチのリモート読み込みを減らせます。キャッシュにない場合はシャード全体のダウンロードとディスク容量が必要です。再利用が少ない場合やシャードが大きすぎる場合は、`shard_cache_gb: 0` でインデックス付きの範囲読み込みを使います。シャードキャッシュが有効でも、疎な Parquet バッチは範囲読み込みを利用できます。再開時にキャッシュ 1 つの上限だけを調整するには、実際のデータセット ID を使ってワーカー環境に `SIMPLETUNER_WEBSHART_SHARD_CACHE_GIB='{"training-images": 96}'` を設定します。サンプラーのチェックポイントを維持したまま上限を変更できます。クロップやサンプリング方式を変更するとデータセットの配置が変わるため、新規の学習で試してください。

### ストレージ容量

巨大データセットでは、特に T5-XXL テキストエンコーダを使う場合、元データ、画像埋め込み、テキスト埋め込みが膨大な容量を消費します。

#### クラウドストレージ

Cloudflare R2 のようなプロバイダを使えば、非常に大規模なデータセットを低コストで保存できます。

`multidatabackend.json` に `aws` タイプを設定する例は [データローダ設定ガイド](DATALOADER.md#local-cache-with-cloud-dataset) を参照してください。

- 画像データはローカルまたは S3 に保存可能
  - 画像が S3 にある場合、前処理速度はネットワーク帯域に依存します
  - 画像がローカルの場合、**学習**時の NVMe スループットを活用しません
- 画像埋め込みとテキスト埋め込みはローカルまたはクラウドに分けて保存可能
  - 埋め込みをクラウドに置いても、並列取得のため学習速度の低下は小さいです

理想的には、すべての画像と埋め込みをクラウドバケットに集約するのが最も簡単で、前処理や再開時のリスクを大幅に減らせます。

#### オンデマンド VAE エンコード

大規模データセットで VAE 潜在のキャッシュ保存が難しい場合、または共有ストレージへのアクセスが遅い場合、`--vae_cache_disable` を使用できます。これにより VAE キャッシュを無効化し、学習中にオンザフライで VAE エンコードを行います。

GPU の計算負荷は増えますが、キャッシュ潜在のストレージ要件とネットワーク I/O を大幅に削減できます。

#### ファイルシステムスキャンキャッシュの保持

データセットが非常に大きく、新規画像のスキャンがボトルネックになる場合、各データローダ設定に `preserve_data_backend_cache=true` を追加すると、新規画像のスキャンを抑止できます。

**注記**: その場合、`image_embeds` のデータバックエンドタイプ（[詳細はこちら](DATALOADER.md#local-cache-with-cloud-dataset)）を使用して、前処理が中断したときにキャッシュリストを別に保持できるようにしてください。これにより起動時の**画像リスト**再スキャンを防げます。

#### データ圧縮

次を `config.json` に追加してデータ圧縮を有効にします:

```json
{
    ...
    "--compress_disk_cache": true,
    ...
}
```

これによりインライン gzip が使われ、大きなテキスト/画像埋め込みが消費するディスク容量を削減できます。

## 🤗 Accelerate での設定

`accelerate config`（`~/.cache/huggingface/accelerate/default_config.yaml`）で SimpleTuner をデプロイする場合、これらの設定は `config/config.env` の内容より優先されます。

DeepSpeed を含まない Accelerate の default_config 例:

```yaml
# this should be updated on EACH node.
machine_rank: 0
# Everything below here is the same on EACH node.
compute_environment: LOCAL_MACHINE
debug: false
distributed_type: MULTI_GPU
downcast_bf16: 'no'
dynamo_config:
  dynamo_backend: NO
enable_cpu_affinity: false
main_process_ip: 10.0.0.100
main_process_port: 8080
main_training_function: main
mixed_precision: bf16
num_machines: 4
num_processes: 32
rdzv_backend: static
same_network: false
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
```

### DeepSpeed

詳細は [専用ページ](DEEPSPEED.md) を参照してください。

マルチノードで DeepSpeed を最適化するには、可能な限り低い ZeRO レベルを使うことが**重要**です。

例えば、80G の NVIDIA GPU は ZeRO レベル 1 のオフロードで Flux の学習が可能で、オーバーヘッドを大幅に抑えられます。

以下の行を追加します:

```yaml
# Update this from MULTI_GPU to DEEPSPEED
distributed_type: DEEPSPEED
deepspeed_config:
  deepspeed_multinode_launcher: standard
  gradient_accumulation_steps: 1
  gradient_clipping: 0.01
  zero3_init_flag: false
  zero_stage: 1
```

### torch compile 最適化

互換性の問題という欠点はありますが、追加の性能を得るために、各ノードの YAML 設定に次を追加して torch compile を有効化できます:

```yaml
dynamo_config:
  # Update this from NO to INDUCTOR
  dynamo_backend: INDUCTOR
  dynamo_mode: max-autotune
  dynamo_use_dynamic: false
  dynamo_use_fullgraph: false
```

## 想定パフォーマンス

- ローカルネットワークで接続された 4x H100 SXM5 ノード
- 各ノード 1TB メモリ
- 同一リージョンの共有 S3 互換データバックエンド（Cloudflare R2）から学習キャッシュをストリーミング
- アクセラレータ当たりバッチサイズ **8**、勾配蓄積なし
  - 実効バッチサイズは **256**
- 解像度 1024px、データバケット有効
- **速度**: 1024x1024 データで Flux.1-dev（12B）をフルランク学習した場合、1 ステップ 15 秒

バッチサイズを下げ、解像度を下げ、torch compile を有効化することで **秒あたりのイテレーション** に近づきます:

- 解像度を 512px に下げ、データバケットを無効化（正方形クロップのみ）
- DeepSpeed の AdamW を Lion fused オプティマイザに変更
- torch compile を max-autotune で有効化
- **速度**: 2 イテレーション/秒

## GPU ヘルスモニタリング

SimpleTuner には自動 GPU ヘルスモニタリングが含まれており、ハードウェア障害を早期に検出します。これは分散学習で特に重要で、単一の GPU 障害がクラスタ全体の計算時間とコストを無駄にする可能性があります。

### GPU サーキットブレーカ

**GPU サーキットブレーカ** は常に有効で、以下を監視します：

- **ECC エラー** - 訂正不可能なメモリエラーを検出（A100/H100 GPU に重要）
- **温度** - サーマルシャットダウン閾値に近づくとアラート
- **スロットリング** - 熱または電力問題によるハードウェアスローダウンを検出
- **CUDA エラー** - トレーニング中のランタイムエラーをキャッチ

GPU 障害が検出されると：

1. `gpu.fault` webhook が送信される（設定されている場合）
2. サーキットブレーカが開き、障害のあるハードウェアでの学習継続を防止
3. トレーニングがクリーンに終了し、オーケストレータがインスタンスを終了できる

### Webhook 設定

`config.json` で webhook を設定して GPU 障害アラートを受信します：

```json
{
  "--webhook_config": "config/webhooks.json"
}
```

Discord アラート用の `webhooks.json` 例：

```json
{
  "webhook_url": "https://discord.com/api/webhooks/...",
  "webhook_type": "discord"
}
```

### マルチノードの考慮事項

マルチノードトレーニングでは：

- 各ノードが独自の GPU ヘルスモニターを実行
- いずれかのノードでの GPU 障害がそのノードから webhook をトリガー
- 分散通信の失敗により、すべてのノードで学習ジョブが失敗
- オーケストレータはクラスタ内のすべてのノードからの障害を監視する必要がある

詳細な webhook ペイロード形式とプログラムによるアクセスについては、[レジリエンスインフラストラクチャ](experimental/cloud/RESILIENCE.ja.md#gpu-circuit-breaker) を参照してください。

## 分散学習の注意点

- すべてのノードで同数のアクセラレータが必要
- 量子化できるのは LoRA/LyCORIS のみで、フルモデルの分散学習には DeepSpeed が必要
- 非常に高コストな操作であり、高バッチサイズは期待以上に遅くなることがあります。予算と GPU 数のバランスを慎重に検討してください。
- （DeepSpeed）ZeRO 3 での学習では検証を無効にする必要がある場合があります
- （DeepSpeed）ZeRO 3 で保存すると分割されたチェックポイントが作られますが、レベル 1 と 2 は想定どおり動作します
- （DeepSpeed）DeepSpeed の CPU ベース最適化器が必要になります。これは最適化状態のシャーディングとオフロードを扱うためです。
