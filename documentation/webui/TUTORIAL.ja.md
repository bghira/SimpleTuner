# SimpleTuner WebUI チュートリアル

## はじめに

このチュートリアルでは、SimpleTuner Web インターフェースの使い方をご案内します。

## 必要なパッケージのインストール

Ubuntu システムの場合、まず必要なパッケージをインストールします:

```bash
apt -y install python3.13-venv python3.13-dev
apt -y install libopenmpi-dev openmpi-bin cuda-toolkit-12-8 libaio-dev # DeepSpeed を使用する場合
apt -y install ffmpeg # ビデオモデルをトレーニングする場合
```

## ワークスペースディレクトリの作成

ワークスペースには、設定ファイル、出力モデル、検証画像、そして場合によってはデータセットが含まれます。

Vast などのプロバイダーでは、`/workspace/simpletuner` ディレクトリを使用できます:

```bash
mkdir -p /workspace/simpletuner
export SIMPLETUNER_WORKSPACE=/workspace/simpletuner
cd $SIMPLETUNER_WORKSPACE
```

ホームディレクトリに作成する場合は:
```bash
mkdir ~/simpletuner-workspace
export SIMPLETUNER_WORKSPACE=~/simpletuner-workspace
cd $SIMPLETUNER_WORKSPACE
```

## SimpleTuner をワークスペースにインストール

依存関係をインストールするための仮想環境を作成します:

```bash
python3.13 -m venv .venv
. .venv/bin/activate
```

### CUDA 固有の依存関係

NVIDIA ユーザーは、すべての正しい依存関係を取得するために CUDA extras を使用する必要があります:

```bash
pip install -e 'simpletuner[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
# CUDA 13 / Blackwell users (NVIDIA B-series GPUs):
# pip install -e 'simpletuner[cuda13]' --extra-index-url https://download.pytorch.org/whl/cu132
# または、git 経由でクローンした場合:
# pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
```

Apple や ROCm ハードウェアのユーザー向けの他の extras については、[インストール手順](../INSTALL.md)を参照してください。

## サーバーの起動

ポート 8080 で SSL を有効にしてサーバーを起動するには:

```bash
# DeepSpeed の場合、CUDA_HOME を正しい場所に向ける必要があります
export CUDA_HOME=/usr/local/cuda-12.8
export LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib/stubs:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/targets/x86_64-linux/lib/stubs:$LD_LIBRARY_PATH

simpletuner server --ssl --port 8080
```

次に、ウェブブラウザで https://localhost:8080 にアクセスします。

SSH 経由でポートをフォワーディングする必要がある場合があります。例えば:

```bash
ssh -L 8080:localhost:8080 user@remote-server
```

> **ヒント:** 既存の設定環境(例: 以前の CLI 使用から)がある場合、`--env` を使ってサーバーを起動すると、サーバーの準備が整い次第、自動的にトレーニングを開始できます:
>
> ```bash
> simpletuner server --ssl --port 8080 --env my-training-config
> ```
>
> `--env` を指定すると、サーバーの準備が整い次第、学習が始まります。手動で開始するには、WebUI で環境を選択し、**Run** をクリックします。

## 初回セットアップ: 管理者アカウントの作成

ローカル学習にはシングルユーザーモードを利用できます。複数ユーザーでの利用や管理対象の Cloudflare Tunnel を有効にするには、**Manage Users** で最初の管理者を作成し、サインインしてください。

メールアドレス、ユーザー名、および安全なパスワードを入力してください。このアカウントは完全な管理者権限を持ちます。

### ユーザー管理

セットアップ後、**ユーザー管理**ページ(管理者としてログインしているときにサイドバーからアクセス可能)からユーザーを管理できます:

- **ユーザータブ**: ユーザーアカウントの作成、編集、削除。権限レベル(閲覧者、研究者、リーダー、管理者)の割り当て。
- **レベルタブ**: きめ細かいアクセス制御を持つカスタム権限レベルの定義。
- **認証プロバイダータブ**: シングルサインオンのための外部認証(OIDC、LDAP)の設定。
- **登録タブ**: 新しいユーザーの自己登録を許可するかどうかの制御(デフォルトでは無効)。

### 自動化のための API キー

ユーザーは、プロフィールまたは管理者パネルからスクリプトアクセス用の API キーを生成できます。API キーは `st_` プレフィックスを使用し、`X-API-Key` ヘッダーで使用できます:

```bash
curl -s http://localhost:8080/api/training/status \
  -H 'X-API-Key: st_your_key_here'
```

> **注意:** プライベート/内部デプロイメントの場合、公開登録を無効にしたままにし、管理者パネルを通じて手動でユーザーアカウントを作成してください。

## WebUI の使用

### オンボーディングステップ

ページが読み込まれると、環境をセットアップするためのオンボーディング質問が表示されます。

**Create Your First Environment** では **Set up with agent** を選べます。Agents が無効な場合は、インストール済みのコーディングツールを選んで有効にします。選択した環境設定を引き継いだフローティングチャットが開き、エージェントが残りの設定に必要な情報を尋ねます。

#### 設定ディレクトリ

特別な設定値 `configs_dir` は、すべての SimpleTuner 設定を含むフォルダを指すために導入されました。サブディレクトリに整理することが推奨されます - **Web UI がこれを自動的に行います**:

```
configs/
├── an-environment-named-something
│   ├── config.json
│   ├── lycoris_config.json
│   └── multidatabackend-DataBackend-Name.json
```

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/4be22081-f13d-4aed-a87c-2313ddefc8a4" />

##### コマンドライン使用からの移行

以前に WebUI なしで SimpleTuner を使用していた場合、既存の config/ フォルダを指すことで、すべての環境が自動的に検出されます。

#### 出力ディレクトリ

チェックポイントや検証画像などの出力を保存する場所を指定し、**Save & Continue** を選びます。

[![セットアップウィザードの出力先](screenshots/onboarding-output.png)](screenshots/onboarding-output.png)

#### (マルチ-)GPU の選択と設定

デフォルトパスの設定後、マルチ GPU を設定できるステップに到達します(NVIDIA システムで撮影)

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/61d5a7bc-0a02-4a0a-8df0-207cce4b7bc1" />

複数の GPU があり、2 番目のものだけを使用したい場合は、ここで設定できます。

複数の GPU を使う場合は、データセットが[実効バッチサイズ](#マルチ-gpu-バッチサイズの考慮事項)を満たすか確認してください。

#### 最初のトレーニング環境の作成

`configs_dir` に既存の設定が見つからなかった場合、**最初のトレーニング環境**を作成するよう求められます。

環境名、モデルファミリー、バリアントを指定します。同梱の設定例から始めるには **Bootstrap From Example** を使います。**Create Environment** で保存するか、**Set up with agent** でチャットに進みます。

[![最初の環境の作成フォームとエージェント設定の選択肢](screenshots/onboarding-first-environment.png)](screenshots/onboarding-first-environment.png)

### トレーニング環境の切り替え

既存の設定環境がある場合、このドロップダウンメニューに表示されます。

それ以外の場合、オンボーディング中に作成したオプションが既に選択されアクティブになっています。

<img width="448" height="225" alt="image" src="https://github.com/user-attachments/assets/66fef6a9-2040-47fd-b22d-918470677992" />

**設定の管理**を使用して、環境、データローダー、その他の設定のリストがある `Environment` タブに移動します。

### 設定ウィザード

最も重要な設定のいくつかを、分かりやすいブートストラップで設定するための包括的なセットアップウィザードを提供するために努力しました。

どのステップでも **Send to agent** を選ぶと、それまでの選択を引き継いでフローティングチャットで続けられます。既存の会話や下書きがある場合は、そのまま残すか、ウィザード用の新しいチャットを始めるかを選べます。

<img width="470" height="358" alt="image" src="https://github.com/user-attachments/assets/e4bf1a4e-716c-4101-b753-e9e24bb42d8a" />

サイドバーから **Wizard** を開き、**Model Family** でトレーニングするアーキテクチャを選びます。複数のバリアントがある場合は、次のステップで選びます。

[![ウィザードのモデルファミリー選択画面](screenshots/wizard-model-family.png)](screenshots/wizard-model-family.png)

#### LoRA モデルオプション

LoRA をトレーニングしたい場合、ここでモデルの量子化オプションを設定できます。

一般的に、Stable Diffusion タイプのモデルをトレーニングしている場合を除き、int8-quanto が推奨されます。品質を損なうことなく、より高いバッチサイズを可能にします。

Cosmos2、Sana、PixArt などの一部の小さなモデルは、量子化を好みません。

<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/c2e721f2-b4da-4cd0-84fd-7ac81993e87c" />

#### フルランクトレーニング

**Full Model** を選び、**Acceleration Strategy** で **None**、**DeepSpeed**、**FSDP2** のいずれかを選ぶと、対応する設定が表示されます。アテンションのコンテキストを複数の GPU に分割するには、**Context Parallel Size** を 1 より大きくします。

[![フルモデルのトレーニングで FSDP2 を選択した画面](screenshots/full-rank-strategy.png)](screenshots/full-rank-strategy.png)

#### トレーニング期間の設定

トレーニング時間をエポックまたはステップのどちらで測定するかを決定する必要があります。最終的にはほぼ同じですが、人によって好みが分かれることがあります。

<img width="508" height="475" alt="image" src="https://github.com/user-attachments/assets/dcb54279-0ce7-4c66-a9ab-4dd26f87278c" />

#### Hugging Face Hub を介したモデルの共有

オプションで、最終的な*および*中間チェックポイントを [Hugging Face Hub](https://hf.co) に公開できますが、アカウントが必要です - ウィザードまたは公開タブからハブにログインできます。いずれにしても、いつでも気が変わって有効または無効にすることができます。

モデルを公開する場合、モデルを一般公開したくない場合は `Private repo` を選択することを忘れないでください。

<img width="508" height="370" alt="image" src="https://github.com/user-attachments/assets/8d2d282b-e66f-48a8-a40e-4e4ecc2d280b" />

既存モデルの履歴をまとめるには、**Publishing → Repository** でリポジトリ ID 全体を確認し、**Super-squash history…** を選択します。確認のために ID 全体を入力すると、現在のファイルを維持したまま、リモートの `main` ブランチの履歴が直ちに 1 つのコミットに置き換わります。**この操作は取り消せません。** 共有環境では管理者のみが実行できます。

#### チェックポイント頻度

この例では 100 ステップごとにチェックポイントを保存し、最新の 5 個を保持します。保存したチェックポイントから学習を再開できます。

[![保存間隔が 100 ステップ、保持数が 5 の設定](screenshots/checkpoint-frequency.png)](screenshots/checkpoint-frequency.png)

<a id="tutorial-validations"></a>

#### モデルの検証

検証を有効にしてプロンプトを入力し、何ステップごとにサンプルを生成するかを指定します。複数のプロンプトを使う場合は、ウィザードの完了後に **Validations & Output** でライブラリを追加します。

検証中の途中画像を設定済みの raw webhook に送るには、**Stream validation previews** を有効にし、サンプリング何ステップごとに送るかを指定します。対応モデルには HDiT+、DeepFloyd IF、Flux、SDXL、SD3 があります。

[![検証プロンプトとプレビュー間隔](screenshots/wizard-validation.png)](screenshots/wizard-validation.png)

サンプルが保存されたら、**Checkpoints** で該当するステップを選びます。**Validation Gallery** のサムネイルをクリックすると原寸で表示されます。

[![高山の湖のサンプルがある検証ギャラリー](screenshots/checkpoint-gallery.png)](screenshots/checkpoint-gallery.png)

外部スクリプトやチェックポイントの保存・アップロード時に使えるフックは、[オプションと使用例](../OPTIONS.ja.md#-validation_external_script)を参照してください。

??? example "プロンプトライブラリで参照画像を使う場合"

    参照画像を受け取るモデルでは、テキストプロンプトと編集指示を同じライブラリに登録できます。編集項目の `image_path` にワーカー上のファイルを指定します。相対パスの基準はライブラリのあるディレクトリです。

    ```json
    {"landscape": "A snowy hill", "restyle": {"prompt": "Paint this in watercolor", "image_path": "images/hill.png"}}
    ```

#### トレーニング統計のログ記録

**SimpleTuner (Local)** を選ぶと、指標と検証サンプルがトレーニングの出力先に保存されます。**Metrics → Training Runs** で確認できます。外部トラッカーや **None** も選べます。

[![SimpleTuner (Local) を選択したログ設定](screenshots/wizard-logging.png)](screenshots/wizard-logging.png)

注意: 個人データ、トレーニングログ、キャプション、またはデータは SimpleTuner プロジェクト開発者に**決して**送信されません。データの制御は**あなた**の手にあります。

#### データセット設定

現在の設定を使うには **Keep existing datasets**、データセットウィザードを開くには **Create new dataset** を選びます。

<img width="508" height="290" alt="image" src="https://github.com/user-attachments/assets/b5a7f883-e180-4662-b84c-fff609c6b1df" />

##### データセットウィザード

新しいデータセットを作成することを選択した場合、次のウィザードが表示され、ローカルまたはクラウドのデータセットの追加を案内されます。

<img width="508" height="332" alt="image" src="https://github.com/user-attachments/assets/c523930b-563e-4b5d-b104-8e7ce4658b2c" />

データセットの種類と保存先を選びます。音声対応モデルでは **Audio Dataset** が表示されます。TAR または Parquet 形式の画像シャードには **webshart dataset** を選びます。

[![データセットの種類と webshart などの保存形式](screenshots/dataset-type.png)](screenshots/dataset-type.png)

ログイン中の管理者は、データセットのストレージ設定にある **Browse Cloudflare R2 buckets** で管轄区域に応じたバケットを選べます。

ローカルデータには **Browse directories** を開きます。表示中のフォルダーなら **Use Current**、子フォルダーならクリックして **Select: フォルダー名** で確定します。**New Folder** と **Upload** も利用できます。

[![ローカルのフォルダー選択画面で portraits を選択](screenshots/dataset-directory.png)](screenshots/dataset-directory.png)

その後、解像度値とクロッピングの設定を案内されます。

キャプションを設定するステップに到達したら、どのオプションが正しいか**慎重に検討**してください。

単一のトリガーワードを使用したい場合は、**インスタンスプロンプト**オプションになります。

<img width="1146" height="896" alt="image" src="https://github.com/user-attachments/assets/6252bf9a-5e68-41c6-8a95-906993f2f546" />

##### オプション: ブラウザからデータセットをアップロード

画像とキャプションがまだボックスにない場合、データセットウィザードには**ディレクトリを参照**の横に**アップロード**ボタンが含まれるようになりました。次のことができます:

- 設定されたデータセットディレクトリの下に新しいサブフォルダを作成し、個々のファイルまたは ZIP をアップロードします(画像と .txt/.jsonl/.csv メタデータが受け入れられます)。
- SimpleTuner にそのフォルダに ZIP を展開させます(ローカルバックエンド用にサイズ設定されています。非常に大きなアーカイブは拒否されます)。
- UI を離れることなく、ブラウザで新しくアップロードされたフォルダをすぐに選択し、ウィザードを続行します。

##### ワーカーのデータセット設定を編集する

**Dataset** には読み取り専用の設定とワーカー名が表示されます。**Pull locally** で設定をサーバーにコピーします。

[![studio-gpu の読み取り専用設定と Pull locally ボタン](screenshots/worker-dataset-pull.png)](screenshots/worker-dataset-pull.png)

**Enable local copy** を選び、データセットを編集して保存します。変更は次の実行から有効です。スキャンはサーバーのストレージ認証情報を、リモート学習はワーカーの認証情報を使います。

[![ローカルコピーの準備完了を示す Enable local copy ボタン](screenshots/worker-dataset-enable.png)](screenshots/worker-dataset-enable.png)

#### 学習率、バッチサイズ、オプティマイザ

プリセットを選ぶと、オプティマイザ、学習率、バッチサイズ、勾配累積がまとめて設定されます。個別に指定するには **Manual configuration** を選びます。

[![プリセット別の学習率、バッチサイズ、勾配累積](screenshots/optimizer-presets.png)](screenshots/optimizer-presets.png)

##### マルチ GPU バッチサイズの考慮事項 {#マルチ-gpu-バッチサイズの考慮事項}

複数の GPU でトレーニングする場合、データセットは**有効なバッチサイズ**に対応する必要があることに注意してください:

```
effective_batch_size = train_batch_size × num_gpus × gradient_accumulation_steps
```

データセットがこの値より小さい場合、SimpleTuner は特定のガイダンスを含むエラーを発生させます。次のことができます:

- バッチサイズを減らす
- データセット設定で `repeats` 値を増やす
- 詳細設定で**データセットオーバーサブスクリプションを許可**を有効にして、繰り返しを自動的に調整する

データセットのサイズ設定の詳細については、[DATALOADER.md](../DATALOADER.md#multi-gpu-training-and-dataset-sizing) を参照してください。

#### メモリ最適化プリセット

**Model** で **Full Form** を選択し、**Memory Optimisation** の **Load Presets** をクリックします。

[![Model タブのメモリ設定にある Load Presets ボタン](screenshots/model-memory-section.png)](screenshots/model-memory-section.png)

モデルに合わせてプリセットを選び、**Apply to Form** で反映してから **Save** で環境を保存します。

[![フォームに反映する Balanced ブロックスワッププリセット](screenshots/memory-presets.png)](screenshots/memory-presets.png)

#### 確認と保存

設定内容を確認します。変更する場合は **Edit** で戻り、**Finish** で現在の環境に設定を反映します。

[![Edit と Finish がある設定の確認画面](screenshots/wizard-review.png)](screenshots/wizard-review.png)

保存した設定は **Environment → Configurations** で管理します。**Model**、**Dataloader**、**Webhook**、**LyCORIS** を選ぶと一覧を絞り込めます。編集中の環境には **Active** バッジが付きます。

[![保存済みの設定一覧で monet-512 に付いた Active バッジ](screenshots/training-environments.png)](screenshots/training-environments.png)

**Basic → Easy Mode** で **Dataset and checkpoints** を確認します。未設定の項目に Default 環境の値を使うには、**Full Form** に切り替え、**Project Settings** の **Advanced** を開いて **Use environment defaults** を有効にします。

[![Easy Mode のデータセットとチェックポイント設定、右上の Full Form ボタン](screenshots/basic-easy-mode.png)](screenshots/basic-easy-mode.png)

### トレーニングの進捗を確認する

ページ下部の **Training Events** を開きます。ワーカーのログが届いたら **Worker** で名前を選ぶと、そのマシンのログだけを追えます。**Training Progress** は見出しの矢印で折りたためます。

各 **Training Progress** カードの右下にある **ETA** は、検証時間を除いた残りの学習ステップの推定所要時間です。トレーナーが最初の推定値を送信すると、**Updated** の横に表示されます。

検証中は、**Training step** に検証対象の学習ステップが表示されます。**Validation step** と進捗バーでサンプル生成の進み具合を確認できます。

検証通知には、完了したプロンプト数、総数、全体の進捗率が表示されます。アダプターの実行ごとに、すべての解像度で生成が終わったプロンプトを 1 件として数えます。残り時間の推定には、同じセッションの前回までの検証を含め、直近で完了した最大 5 件のプロンプトの所要時間を使います。最初のプロンプトが完了するとカウントダウンが始まり、解像度が変わってサンプリングのステップ数がリセットされても続きます。

[![検証中の studio-gpu のイベントに絞ったログ](screenshots/training-events-worker.png)](screenshots/training-events-worker.png)

**Training Events** で生成済みの検証画像を開きます。矢印で同じ学習ステップの出力を切り替えられます。**Step** スライダーを動かすと、同じ実行とワーカーの履歴がパネルに残っている範囲でステップごとの結果を比較できます。同じプロンプトと出力番号の画像があれば、その画像が表示されます。新しいステップが届いても表示中の画像は変わりません。

履歴の長さを変更するには、**Settings → Configuration → Training progress** を開き、**Validation steps to keep** を設定します。既定では、サーバーは全ジョブを通じて直近の 32 ステップを保持します。同じジョブ、ワーカー、ステップのプロンプトは複数あっても 1 ステップと数えます。出力イベントの上限は 500 件のため、プロンプトが多い場合は表示されるステップ数が少なくなることがあります。

上限を下げて保存すると、開いているスライダーからも古いサンプルがすぐに消えます。表示中のステップが削除されると、ビューアーは同じ実行の別のステップに移動するか、ほかにステップがなければ閉じます。サーバーを再起動するとメモリ上の履歴は消えます。ディスクに保存したファイルは引き続き利用できます。

保存済みの画像はチェックポイントの[検証ギャラリー](#tutorial-validations)で確認できます。端末では `simpletuner monitor JOB_ID` でジョブのログ、検証出力、データセット設定を確認できます。

### サーバーを終了する

**Shutdown** をクリックすると停止対象を選べます。**Stop local jobs** は既定でオンです。ローカルトレーナーを実行したままサーバー再起動後に再接続するには、チェックを外します。リモート学習も停止する場合は **Stop worker jobs** を選んでから確定します。

## エージェント { #notification-agents }

- **コーディングツールを接続する。** 管理者として **Administration → Agents → Configuration** を開き、**Set up an agent** を選びます。サーバーにインストール済みのツールを選び、必要なら SimpleTuner の実行ユーザーでツールにログインしてから、**Continue → Enable agents** を選びます。

![Codex を選択し、Continue を押せる状態のセットアップ画面](screenshots/agents-setup.png)

- **学習について質問する。** **Interact** で「今は何を学習中？」「直近の検証画像を確認して」と聞いてみましょう。**Provide extra info to agent** をオンにすると、選択中の環境の情報を共有できます。他のページではロボットのボタンからチャットを開けます。

![実行中の学習についての質問を入力した Interact のチャット画面](screenshots/agents-interact.png)

- **作業を自動化する。** **Templates** で指示の確認や作成ができます。自動実行は初期状態でオフです。組み込みの修復テンプレートはファイルを変更してプルリクエストを作成できるため、有効にする前に指示を確認してください。
- **結果を確認する。** **Runs → View log** で、そのジョブに対してツールが行った操作を確認できます。

ターミナルでのチャットとテンプレート操作は[エージェントガイド](AGENTS_GUIDE.ja.md)を参照してください。

## ローカル学習メトリクス

**Metrics → Training Runs** を開き、一覧から実行を選びます。この例のグラフでは、100 ステップにわたる `train_loss` の変化を確認できます。

ワーカーが以前のジョブのチェックポイントから学習を再開すると、ドロップダウンには一連のジョブが 1 件の実行として表示され、ジョブ数も示されます。グラフにはチェックポイントまでの元のサンプルと、再開後のジョブのサンプルが表示されます。最初から学習を始めた場合は別の実行になります。

[![Alpine lake LoRA を選んだ状態でのステップ別学習損失](screenshots/metrics-training-run.png)](screenshots/metrics-training-run.png)

オフラインレポートとメトリクス API については[ローカル学習メトリクス](LOCAL_METRICS.ja.md)を参照してください。
