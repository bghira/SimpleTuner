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
> これは、サーバーを起動してから WebUI で手動で「トレーニング開始」をクリックするのと同等ですが、無人起動が可能です。

## 初回セットアップ: 管理者アカウントの作成

初回起動時、SimpleTuner は管理者アカウントの作成を要求します。初めて WebUI にアクセスすると、最初の管理者ユーザーを作成するよう促すセットアップ画面が表示されます。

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

新規ユーザーの場合、設定とデータセットのデフォルトの場所は `~/.simpletuner/` となり、データセットをより多くのスペースがある場所に移動することが推奨されます:

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/c5b3ab53-654e-4a9b-8e2d-7951f11619ef" />


#### (マルチ-)GPU の選択と設定

デフォルトパスの設定後、マルチ GPU を設定できるステップに到達します(NVIDIA システムで撮影)

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/61d5a7bc-0a02-4a0a-8df0-207cce4b7bc1" />

複数の GPU があり、2 番目のものだけを使用したい場合は、ここで設定できます。

> **マルチ GPU ユーザーへの注意:** 複数の GPU でトレーニングする場合、データセットサイズの要件は比例して増加します。有効なバッチサイズは `train_batch_size × num_gpus × gradient_accumulation_steps` として計算されます。データセットがこの値より小さい場合は、データセット設定で `repeats` 設定を増やすか、詳細設定で `--allow_dataset_oversubscription` オプションを有効にする必要があります。詳細については、以下の[バッチサイズセクション](#マルチ-gpu-バッチサイズの考慮事項)を参照してください。

#### 最初のトレーニング環境の作成

`configs_dir` に既存の設定が見つからなかった場合、**最初のトレーニング環境**を作成するよう求められます:

<img width="500" height="640" alt="image" src="https://github.com/user-attachments/assets/2110287a-16fd-4f87-893b-86d2a555a10f" />

**例から起動**を使用して、開始する例の設定を選択するか、説明的な名前を入力してランダムな環境を作成することもできます。セットアップウィザードを使用したい場合は後者を選択してください。

### トレーニング環境の切り替え

既存の設定環境がある場合、このドロップダウンメニューに表示されます。

それ以外の場合、オンボーディング中に作成したオプションが既に選択されアクティブになっています。

<img width="448" height="225" alt="image" src="https://github.com/user-attachments/assets/66fef6a9-2040-47fd-b22d-918470677992" />

**設定の管理**を使用して、環境、データローダー、その他の設定のリストがある `Environment` タブに移動します。

### 設定ウィザード

最も重要な設定のいくつかを、分かりやすいブートストラップで設定するための包括的なセットアップウィザードを提供するために努力しました。

どのステップでも **Send to agent** を選ぶと、それまでの選択を引き継いでフローティングチャットで続けられます。既存の会話や下書きがある場合は、そのまま残すか、ウィザード用の新しいチャットを始めるかを選べます。

<img width="470" height="358" alt="image" src="https://github.com/user-attachments/assets/e4bf1a4e-716c-4101-b753-e9e24bb42d8a" />

左上のナビゲーションメニューで、ウィザードボタンをクリックすると選択ダイアログが表示されます:

<img width="448" height="440" alt="image" src="https://github.com/user-attachments/assets/68324fa8-3ca9-45b1-b947-1e7738fd1d8c" />

そして、すべての組み込みモデルバリアントが提供されます。各バリアントは、アテンションマスキングや拡張トークン制限などの必要な設定を事前に有効にします。

#### LoRA モデルオプション

LoRA をトレーニングしたい場合、ここでモデルの量子化オプションを設定できます。

一般的に、Stable Diffusion タイプのモデルをトレーニングしている場合を除き、int8-quanto が推奨されます。品質を損なうことなく、より高いバッチサイズを可能にします。

Cosmos2、Sana、PixArt などの一部の小さなモデルは、量子化を好みません。

<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/c2e721f2-b4da-4cd0-84fd-7ac81993e87c" />

#### フルランクトレーニング

フルランクトレーニングは推奨されません。通常、同じデータセットの場合、LoRA/LyCORIS よりもはるかに長い時間がかかり、リソースのコストも高くなります。

ただし、完全なチェックポイントをトレーニングしたい場合は、Auraflow、Flux などの大きなモデルに必要な DeepSpeed ZeRO ステージをここで設定できます。

FSDP2 はサポートされていますが、このウィザードでは設定できません。DeepSpeed を無効のままにして、後で使用したい場合は FSDP2 を手動で設定してください

<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/88438f1c-b0a2-4249-afd0-7878aa1abada" />


#### トレーニング期間の設定

トレーニング時間をエポックまたはステップのどちらで測定するかを決定する必要があります。最終的にはほぼ同じですが、人によって好みが分かれることがあります。

<img width="508" height="475" alt="image" src="https://github.com/user-attachments/assets/dcb54279-0ce7-4c66-a9ab-4dd26f87278c" />

#### Hugging Face Hub を介したモデルの共有

オプションで、最終的な*および*中間チェックポイントを [Hugging Face Hub](https://hf.co) に公開できますが、アカウントが必要です - ウィザードまたは公開タブからハブにログインできます。いずれにしても、いつでも気が変わって有効または無効にすることができます。

モデルを公開する場合、モデルを一般公開したくない場合は `Private repo` を選択することを忘れないでください。

<img width="508" height="370" alt="image" src="https://github.com/user-attachments/assets/8d2d282b-e66f-48a8-a40e-4e4ecc2d280b" />

#### チェックポイント頻度

トレーニング中、モデルは定期的にディスクへ保存されます。より多くのチェックポイントを保持するには、より多くのディスク容量が必要です。

チェックポイントがあると、すべてのステップを繰り返さずに後でトレーニングを再開できます。いくつかのチェックポイントを保持しておくと、モデルの複数のバージョンを試し、自分にとって最も良いものを残せます。

10% ごとにチェックポイントを保持することが推奨されますが、トレーニングするデータ量によって異なります。小さなデータセットでは、過学習していないことを確認するために頻繁にチェックポイントを保存するとよいでしょう。

非常に大きなデータセットでは、ディスクへの書き込みに時間を浪費しないよう、チェックポイント間隔を長くする方が有利です。

<img width="508" height="485" alt="image" src="https://github.com/user-attachments/assets/c7b1cd0b-a1b9-47ec-87f9-1ecac2e0841a" />

#### モデルの検証

トレーナーに定期的に画像を生成させたい場合は、ウィザードのこの時点で単一の検証プロンプトを設定できます。複数のプロンプトライブラリは、ウィザード完了後に `Validations & Output` タブで設定できます。

参照画像を受け取るモデルでは、テキストプロンプトと編集指示を同じライブラリに登録できます。編集項目の `image_path` にワーカー上のファイルを指定します。相対パスの基準はライブラリのあるディレクトリです。

```json
{"landscape": "A snowy hill", "restyle": {"prompt": "Paint this in watercolor", "image_path": "images/hill.png"}}
```

検証を独自のスクリプトやサービスにアウトソースしたいですか? ウィザード後に検証タブで**検証方法**を `external-script` に切り替え、`--validation_external_script` を指定してください。`{local_checkpoint_path}`、`{global_step}`、`{tracker_run_name}`、`{tracker_project_name}`、`{model_family}`、`{huggingface_path}` などのプレースホルダーを使用して、トレーニングコンテキストをスクリプトに渡すことができます。また、任意の `validation_*` 設定値(例: `validation_num_inference_steps`、`validation_guidance`、`validation_noise_scheduler`)も使用できます。トレーニングをブロックせずに実行するには、`--validation_external_background` を有効にしてください。

チェックポイントがディスクに保存された瞬間にフックが必要ですか? 各保存の直後(アップロード開始前)にスクリプトを実行するには、`--post_checkpoint_script` を使用してください。同じプレースホルダーを受け入れ、`{remote_checkpoint_path}` は空のままです。

SimpleTuner の組み込み公開プロバイダー(または Hugging Face Hub アップロード)を保持しながら、リモート URL で独自の自動化をトリガーしたい場合は、代わりに `--post_upload_script` を使用してください。プレースホルダー `{remote_checkpoint_path}`、`{local_checkpoint_path}`、`{global_step}`、`{tracker_run_name}`、`{tracker_project_name}`、`{model_family}`、`{huggingface_path}` を使用して、アップロードごとに 1 回実行されます。SimpleTuner はスクリプトの出力をキャプチャしません—スクリプトから直接トラッカーの更新を発行してください。

フックの例:

```bash
--post_upload_script='/opt/hooks/notify.sh {remote_checkpoint_path} {tracker_project_name} {tracker_run_name}'
```

ここで、`notify.sh` は URL をトラッカーの Web API に投稿します。Slack、カスタムダッシュボード、またはその他の統合に自由に適応させてください。

実際のサンプル: `simpletuner/examples/_shared/external-validation/replicate_post_upload.py` は、`{remote_checkpoint_path}`、`{model_family}`、`{model_type}`、`{lora_type}`、`{huggingface_path}` を使用して、アップロード後に Replicate 推論をトリガーする方法を示しています。

別のサンプル: `simpletuner/examples/_shared/external-validation/wavespeed_post_upload.py` は WaveSpeed API を呼び出し、同じプレースホルダーを使用して結果をポーリングします。

Flux に焦点を当てたサンプル: `simpletuner/examples/_shared/external-validation/fal_post_upload.py` は fal.ai Flux LoRA エンドポイントを呼び出します。`FAL_KEY` が必要で、`model_family` に `flux` が含まれている場合にのみ実行されます。

ローカル GPU サンプル: `simpletuner/examples/_shared/external-validation/use_second_gpu.py` は別の GPU(デフォルトは `cuda:1`)で Flux LoRA 推論を実行し、アップロードが発生しない場合でも使用できます。

<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/e699ba57-526b-4f60-9e8c-0ba410761c9f" />

#### トレーニング統計のログ記録

SimpleTuner は、トレーニング統計を送信したい場合、複数のターゲット API をサポートしています。

注意: 個人データ、トレーニングログ、キャプション、またはデータは SimpleTuner プロジェクト開発者に**決して**送信されません。データの制御は**あなた**の手にあります。

<img width="508" height="438" alt="image" src="https://github.com/user-attachments/assets/0f8d15c5-456f-4637-af7e-c2f5f31cb968" />

#### データセット設定

この時点で、既存のデータセットを保持するか、データセット作成ウィザードを通じて新しい設定を作成する(他のデータセットはそのまま)かを決定できます。クリックすると表示されます。

<img width="508" height="290" alt="image" src="https://github.com/user-attachments/assets/b5a7f883-e180-4662-b84c-fff609c6b1df" />

**Datasets** に表示されるワーカーの設定は読み取り専用です。編集には **Pull locally**、**Enable local copy** の順に選びます。スキャンにはサーバー、学習にはワーカーのストレージ認証情報が使われます。保存した変更は次回の実行で反映されます。Cloudflare R2 では、ログイン中の管理者が **Browse Cloudflare R2 buckets** で管轄区域別にバケットを選択できます。

##### データセットウィザード

新しいデータセットを作成することを選択した場合、次のウィザードが表示され、ローカルまたはクラウドのデータセットの追加を案内されます。

<img width="508" height="332" alt="image" src="https://github.com/user-attachments/assets/c523930b-563e-4b5d-b104-8e7ce4658b2c" />

<img width="508" height="508" alt="image" src="https://github.com/user-attachments/assets/c263f58e-fd85-437e-811a-967b94e309fd" />

ローカルデータセットの場合、**ディレクトリを参照**ボタンを使用してデータセットブラウザモーダルにアクセスできます。

<img width="396" height="576" alt="image" src="https://github.com/user-attachments/assets/14c51685-3559-4d16-be59-ed4b0959ca32" />

オンボーディング中にデータセットディレクトリを正しく指定した場合、ここにファイルが表示されます。

追加したいディレクトリをクリックして、**ディレクトリを選択**してください。

<img width="454" height="356" alt="image" src="https://github.com/user-attachments/assets/1d482655-158a-4e3f-93b7-ef158396813c" />

その後、解像度値とクロッピングの設定を案内されます。

キャプションを設定するステップに到達したら、どのオプションが正しいか**慎重に検討**してください。

単一のトリガーワードを使用したい場合は、**インスタンスプロンプト**オプションになります。

<img width="1146" height="896" alt="image" src="https://github.com/user-attachments/assets/6252bf9a-5e68-41c6-8a95-906993f2f546" />

##### オプション: ブラウザからデータセットをアップロード

画像とキャプションがまだボックスにない場合、データセットウィザードには**ディレクトリを参照**の横に**アップロード**ボタンが含まれるようになりました。次のことができます:

- 設定されたデータセットディレクトリの下に新しいサブフォルダを作成し、個々のファイルまたは ZIP をアップロードします(画像と .txt/.jsonl/.csv メタデータが受け入れられます)。
- SimpleTuner にそのフォルダに ZIP を展開させます(ローカルバックエンド用にサイズ設定されています。非常に大きなアーカイブは拒否されます)。
- UI を離れることなく、ブラウザで新しくアップロードされたフォルダをすぐに選択し、ウィザードを続行します。

#### 学習率、バッチサイズ、オプティマイザ

データセットウィザードを完了すると(または既存のデータセットを保持することを選択した場合)、オプティマイザ/学習率とバッチサイズのプリセットが提供されます。

これらは、初心者が最初のいくつかのトレーニング実行でやや良い選択をするのに役立つ出発点です - 経験豊富なユーザーは、完全な制御のために**手動設定**を使用してください。

**注意**: 後で DeepSpeed を使用する予定がある場合、ここでのオプティマイザの選択はあまり重要ではありません。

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

<img width="1118" height="1015" alt="image" src="https://github.com/user-attachments/assets/25d5650d-e77b-42fe-b749-06c0ec92b1e2" />

#### メモリ最適化プリセット

コンシューマーハードウェアでのより簡単なセットアップのために、各モデルには、軽量、バランス、または積極的なメモリ節約を選択できるカスタムプリセットが含まれています。

**トレーニング**タブの**メモリ最適化**セクションに、**プリセットの読み込み**ボタンがあります:

<img width="1048" height="940" alt="image" src="https://github.com/user-attachments/assets/804e84f6-7eb8-493e-95d2-a89d930bafa5" />

このインターフェースが表示されます:

<img width="1048" height="940" alt="image" src="https://github.com/user-attachments/assets/775aaee5-c3c0-4659-bbea-ebb39e3eb098" />


#### 確認と保存

選択したすべての値に満足している場合は、ウィザードを**完了**してください。

そして、新しい環境がアクティブに選択され、トレーニングの準備ができていることがわかります!

ほとんどの場合、これらの設定がすべて設定する必要があったものです。追加のデータセットを追加したり、他の設定をいじったりすることもできます。

<img width="1096" height="1403" alt="image" src="https://github.com/user-attachments/assets/29fd0bb3-aab2-4455-9612-583ed949ce64" />

**環境**ページには、新しく設定されたトレーニングジョブと、テンプレートとして使用したい場合に設定をダウンロードまたは複製するボタンが表示されます。

<img width="1881" height="874" alt="image" src="https://github.com/user-attachments/assets/33c0cafa-3fd8-40ee-b6fa-3704b6e698da" />

**注意**: **デフォルト**環境は特別であり、一般的なトレーニング環境として使用することは推奨されません。その設定は、そのオプションを有効にする任意の環境に自動的にマージできます、**環境のデフォルトを使用**:

<img width="1521" height="991" alt="image" src="https://github.com/user-attachments/assets/9d18b0c1-608e-4ab2-be14-65b98907ec69" />

**Training Events** ではワーカー別にログを絞り込み、検証後の画像をギャラリーで開けます。サーバー終了時は **Stop local jobs** が既定でオン、**Stop worker jobs** は任意です。**Stop local jobs** をオフにするとローカル学習を継続し、サーバーの再起動後に再接続できます。

## エージェント { #notification-agents }

サーバー管理者として **Administration → Agents** を開きます。**Easy Mode** で **Set up an agent** を押し、コーディングツールを選んでサーバーが検出できることを確認します。SimpleTuner を実行するアカウントでツールにログインしてください。確認画面には自動実行されるテンプレートが表示されます。新規インストールでは **Enable agents** で手動実行のみが有効になります。**Run for a job** で学習環境を選択し、**Manage automatic runs** でトリガーを設定できます。**Advanced settings** を開くと、カスタムプログラムや指示ディレクトリを含むすべての設定を編集できます。ブラウザーは選択した表示モードを記憶します。

初回は **Configuration** が開き、次回からは最後に使ったタブが開きます。設定済みのツールを有効にすると **Interact** と **Runs** が使えます。**Interact** ではインストール方法や環境設定、学習パラメータについて質問できます。最初のメッセージを送る前にテンプレートを選ぶと、その内容が会話の前提として渡されます。**Provide extra info to agent** は初期状態でオンになり、現在の環境名とデフォルトから変更した設定の名前を次のメッセージに添えます。不要な場合はオフにしてください。パラメーターの検索を依頼すると、候補が 1 件なら自動的に開きます。複数ある場合はサイドバーの検索欄にフォーカスが移り、候補を選べます。次のメッセージを送ると、アシスタントにも検索結果が伝わります。

**Provide extra info to agent** を有効にして、「現在の学習率は？」または「学習率を 0.0001 に変更した場合の差分を見せて」と質問できます。チャットには保存済みの値または WebUI の既定値と、その出所が表示されます。プレビューでは保存せずに変更前後の値を比較できます。対象は数値、チェックボックス、選択肢が決まっている設定です。環境の切り替えを依頼すると、未保存の編集を保持するためにキャンセルした場合も、ブラウザーでの結果とアクティブな環境が表示されます。

「今どのトレーニングが動いていますか？」と尋ねると実行中のジョブを確認できます。過去のジョブを確認するには実行 ID を指定します。サマリーでは、ジョブ送信時に保存されていた環境設定と現在の保存内容を比較します。各ランクからは使用デバイスと、新規に開始したか、どのチェックポイントの何ステップ目から再開したかが報告されます。過去のジョブや未報告のランクでは一部の情報が表示されません。

「最新の検証画像を確認して」と依頼するか、実行 ID とチェックポイント名を指定します。チャットは最大 4 枚のサンプルを番号付きの 1 枚の画像にまとめ、エージェントに渡します。画像入力に対応したモデルを使い、続きは「次のページを見せて」と依頼してください。リモートワーカーから届いた検証画像は、チェックポイントの保存前でも確認できます。リモートのチェックポイント内の画像を見るには、ギャラリー閲覧に対応したリードワーカーが接続されている必要があります。**Checkpoints** ではプレビューをクリックするとギャラリーが開きます。続きを見るには **Load more validation media** またはビューアの次へ進む矢印を選びます。

「トレーニング実行 JOB_ID の次の検証が終わるまで最大 30 分待ってから、新しいサンプルを確認して」と依頼できます。待機できるイベントは、トレーニングの開始、完了、失敗、キャンセル、チェックポイントの保存、検証の完了です。1 回の待機で指定できるのは 1 つのジョブと 1 つのイベントで、待機時間は最長 24 時間です。イベントが発生するか、期限に達するとエージェントが処理を再開します。リモートワーカーのチェックポイント保存や検証完了の通知を受け取るには、サーバーだけでなくワーカーも更新してください。

どちらのチャット画面にもイベント、ジョブ ID、期限が表示されます。待機状態はサーバーの再起動後も保持されるため、ブラウザーを開いたままにする必要はありません。同じ会話を開き直すと続きの返信が表示されます。待機を取り消すには **Cancel wait** を選ぶか、新しいメッセージを送信します。待機を取り消してもトレーニングは停止しません。

自律実行中のエージェントもトレーニングイベントを待てます。**Runs** には **Waiting** ステータスとイベントの詳細が表示されます。イベントが発生するか期限に達すると、履歴に新しい項目を追加せず、同じエージェント実行を再開します。

たとえば「検証用の環境に切り替えて」と依頼し、環境セレクターに表示される名前を指定します。同じブラウザーで環境が切り替わります。未保存の編集がある場合は、破棄する前に確認を求められます。

**Provide extra info to agent** をオンにすると、現在の環境で使うデータローダーのバックエンドについて、設定済みのパスや解像度などの概要もチャットに渡されます。ストレージの認証情報は概要に含まれません。どちらのチャット画面でも、エージェントは一つのフォームで複数の項目を尋ねることができます。たとえばデータセットを移動した場合は、パス選択画面で指定されたバックエンドのファイルまたはフォルダーを選びます。内容を確認してまとめて送信すると、会話が続きます。フォームを閉じた後も、直近の返答から開き直せます。パス選択画面では、WebUI サーバー上のファイルや、設定済みの S3 互換バケット内のオブジェクトを参照できます。それ以外のバックエンドではパスを直接入力してください。

応答を待つ間、全画面チャットとフローティングチャットの両方に CLI が報告した動作が表示されます。バックエンドによっては、エージェントが思考中か、ツールを使用中か、応答を準備中かを確認できます。応答の途中でも表示を切り替えられます。カスタム実行ファイルの場合は、応答が届くまで待機中と表示されます。

Agents の設定では、CLI が受け付けるモデル ID を入力します。空欄にすると CLI の既定モデルを使います。カスタムコマンドには引数の `{model}` で ID を渡せます。**Context settings** では、Interact が各ターンで送る入力の上限を指定できます。SimpleTuner はモデルの上限を検出できた場合はそれを適用し、入力サイズを余裕を持って見積もります。容量が足りなくなると、古い順にやり取りを送信対象から外しますが、チャットには履歴が残ります。指示と最新のメッセージだけで上限を超える場合は、メッセージを短くするか上限を引き上げてください。各ターンは新しい CLI セッションで始まります。Codex（Ollama 使用時を含む）と Claude では CLI のセッション保存を無効にします。Gemini、OpenCode、カスタムコマンドはローカルに記録を残す場合があります。

Training Events パネルの上にある 丸いロボットボタン（**Chat with agent**） を使うと、別のページで作業しながら相談できます。初期設定前は Agents の設定画面が開き、設定後は既定でフローティングチャットが開きます。タイトルバーをドラッグして移動したり、サイズを変えたり、ドックボタンでコンテンツ領域の右端に固定したりできます。**View in Interact interface** を選ぶと、同じ会話を Agents ページ全体で続けられます。Easy Mode では **Hide chat button** と **Show chat button** で表示を切り替えます。**Advanced settings** では、ボタンから Interact を直接開くようにも設定できます。 同じブラウザータブを再読み込みすると、会話とチャットウィンドウの開閉状態が復元されます。ドッキングの有無、フローティング時の位置とサイズ、未送信の下書きと選択したテンプレートも、そのタブにアカウントごとに保存されます。 ウィンドウの幅が狭いときは、**Float Agent chat** でチャットを右下の小さなウィンドウに移せます。横幅いっぱいに戻すには **Expand Agent chat** を選びます。

Interact またはフローティングウィンドウで **Chats** を選ぶと、最近の会話を再開できます。Interact の一覧では、各チャットの横にあるアイコンから、その会話をフローティングウィンドウに直接開けます。現在のチャット名の横にある鉛筆を選ぶと、両方の画面に表示する名前を変更できます。一覧には、自分のアカウントで過去 24 時間に利用し、保存されている会話が表示されます。

メッセージ横の鉛筆で本文を編集できます。その後の会話は保持されます。途中からやり直すには **Rewind to this message** を選んで確定してください。次のターンでは保存した履歴が使われます。巻き戻しの対象はチャットだけで、エージェントが既に変更したファイルや実行した操作には影響しません。

Ollama を使う場合は、サーバー上の利用可能なモデルを一覧から選びます。エージェントを有効にした後、**Manage automatic runs** で組み込みの修復ルールを有効にし、修復を開始するまでの失敗回数を指定します。独自のイベントやプロンプトは **Templates** で編集できます。

Codex、Claude、Gemini、OpenCode は、それぞれのツール設定や承認設定に従います。Ollama を選ぶ場合は、稼働中のローカル Ollama モデルと、コーディングツールを提供する Codex CLI が必要です。モデルは任意で指定できます。カスタムバックエンドには実行ファイルと `{template}` を含む引数を指定します。`{model}` と `{workspace}` も使えます。CLI のファイル、シェル、ネットワーク、公開権限を確認してください。エージェントはサーバーユーザーとして動作し、ワークスペースを変更できます。

**Instruction directories** にはサーバー上の既存のディレクトリを `instructions:team-instructions` のようにコロンで区切って入力します。実行時には各ディレクトリの直下とワークスペースのルートにある `AGENTS.md` と `CLAUDE.md` がリストされます。**Installation and workspace** でパッケージの場所と開始ディレクトリを確認できます。ソースから直接実行する場合や編集可能インストールではチェックアウトから、パッケージインストールではそのパッケージディレクトリから起動します。コード修正やプルリクエストには、インストールと一致するソースチェックアウトを使ってください。**Trusted frontend URL** を空欄にするとローカルサーバーを使用します。指定する場合は、信頼できる HTTPS オリジンまたはローカル HTTP オリジンを入力します。

**Templates** で診断用のプロンプトと説明を入力し、**Built-in** または **Custom** を選びます。**Run manually** で学習環境を名前で選び、実行履歴が複数ある場合は対象の実行を選びます。開始前に **Template contents** を開くと、説明とプロンプトを確認できます。手動実行にはイベントのしきい値は適用されませんが、実行の全体設定は有効である必要があります。プロンプト変数は `{job_id}`、`{config_name}`、`{provider}`、`{status}`、`{worker_ids}`、`{event}`、`{run_id}`、`{api_url}`、`{install_kind}`、`{install_version}`、`{install_revision}`、`{package_path}`、`{workspace}`、`{instruction_files}` です。

> {instruction_files} を読み、{api_url} でジョブ {job_id} のログを確認してください。失敗を要約し、テストを提案してください。編集、公開、再起動、ジョブの再実行は行わないでください。

自動実行にはテンプレートのトリガーを有効にし、対象イベントを選択します。イベントの種類ごとに、テンプレート、ジョブ所有者、プロバイダー、学習設定の組み合わせで別々にカウントします。同じジョブの同じイベントは 1 回までです。設定名がなければジョブ ID ごとにカウントします。`job.failed` のしきい値が 2 なら、同じ系列で 2 回目、4 回目と偶数回の失敗で実行します。`job.completed` は選択されていなくても失敗カウンターをリセットします。再実行ジョブはエージェントの自動トリガーになりません。**Runs → View run** にはジョブ ID、実行 ID、トリガー、時刻、結果、CLI 出力の末尾が表示されます。表示を更新して進捗を確認します。

SimpleTuner はすべてのテンプレートに共通の結果報告手順を追加します。修復を成功とするには、再実行が元の失敗箇所を通過したことを確認する必要があります。学習全体の完了を待つ必要はありません。**Runs** にはエージェントの試行番号、結果、報告されたプルリクエストやコミットが表示されます。未読の失敗またはブロックされた実行がある場合、最新のものについて **Runs** タブに警告が出ます。その実行の詳細を開くと、その失敗が全管理者に対して既読になります。リストの更新だけでは既読になりません。同じ学習ジョブの次の試行には、前の引き継ぎメモ（`last_context`）と利用可能な参照情報が渡されます。メモは簡潔にし、パスはリポジトリからの相対パスにしてください。カスタム CLI は追加された手順に従い、最終 JSON レポートを標準出力に書き出します。終了コードが 0 でも、それだけでは成功になりません。

**Run history** には、環境名とエージェント実行の作成日時が表示されます。**View run** では、ページ分割されたセッション出力を確認できます。CLI がメッセージを JSON で包んでいても、改行は保持されます。

**Runs → View log** では、プレーンテキストや未整形の JSON を含むセッション出力を順番どおりに確認できます。**Readable events** では識別された JSON イベントの概要と展開可能な詳細を、**Raw output** では元のテキストを確認できます。識別された認証情報はマスクされます。長いログはページ操作で確認し、**Refresh log** で最新の出力を取得します。**Configuration → Advanced settings** では、ログを保持する学習ジョブの件数（デフォルトは 20 件）を設定できます。同じジョブは 1 件として、エージェントが最後にセッションを開始した順に数えます。期限切れで削除されるのは完全なログのみで、実行履歴は残ります。この機能の導入前の実行では、**View run** の出力のみを確認できます。

テンプレートを無効にすると、待機中の自動実行がキャンセルされます。削除すると待機中の手動実行もキャンセルされます。履歴には各実行の記録時点のテンプレート名が残ります。

各実行には短期間だけ有効な SimpleTuner の認証情報が割り当てられます。対象ジョブとログ、その実行が作成したリトライ、および対象ワーカーの更新、リビジョン確認、スケジューリング再開に限定され、一般の管理者 API にはアクセスできません。認証情報を使い、稼働中のジョブを維持したままオーケストレーターの停止を要求することもできます。修復テンプレートでは、サービスを再起動する監視プロセスの設定を事前に確認するよう指示します。この API の範囲は CLI 自身のファイルシステムや GitHub へのアクセスを制限しません。組み込みの **Repair a failed training job** はサーバーの `gh` でプルリクエストの公開を指示するため、有効にする前に確認してください。

修復では、各 [永続ワーカー](../experimental/server/WORKERS.md#update-a-workers-source) の専用のクリーンなチェックアウトで更新を許可します。ブランチと完全なコミット SHA を指定し、もとのすべてのワーカーが正確な SHA を報告する新しいセッションで再接続してから、スケジューリングを再開します。リトライは同じランク順のワーカーを使い、新しい出力ディレクトリに保存します。起動記録と検証可能なデータセット設定が必要です。`latest` などの曖昧なチェックポイントは拒否され、明示されたローカルチェックポイントは元の場所に存在することだけを確認します。ファイル内容は検証しません。返されたジョブ ID でリトライを追跡し、エージェントの実行 ID を冪等キーとして使います。

```bash
simpletuner jobs retry "$JOB_ID" --require-revision "$FIX_SHA" --idempotency-key "$RUN_ID" --format json
```

### コマンドラインからエージェントを操作する

CLI は実行中の SimpleTuner サーバーに接続します。既定の接続先は `http://localhost:8001` です。リモートサーバーに接続するには `SIMPLETUNER_HOST` と `SIMPLETUNER_PORT` を設定し、HTTPS では `SIMPLETUNER_SSL_ENABLED=true` を設定します。管理者 API キーは `SIMPLETUNER_API_KEY` に指定します。

`config set` は指定した設定だけを変更します。`config models` でサーバーの Ollama モデルを一覧表示し、`config launcher` でチャット起動ボタンの設定を確認・変更できます。`templates create` と `templates update` には UTF-8 のプロンプトファイルとメタデータのオプション、または `templates export` で出力した JSON ファイルを渡せます。プロンプトのみを更新した場合、ほかの項目は保持されます。`templates triggers` で自動実行イベントと失敗回数のしきい値を設定できます。

```bash
simpletuner agents config show
simpletuner agents config set --backend codex --enabled
simpletuner agents templates create diagnosis.txt --name Diagnosis
simpletuner agents templates list
```

`templates render` はサーバーのコンテキストと結果報告の指示を使って保存済みテンプレートを展開します。エージェントを実行せず、実行履歴も作成しないため、機能が無効でも使えます。`--job` を省略するとジョブ固有の情報は含まれません。指定する場合は対象の環境に属するジョブを使用します。展開したプロンプトにはサーバー上のパスが含まれる場合があります。実行するには `runs start` を使い、詳細は `runs show`、保持されているログは `runs log` で確認します。特定の失敗を確認済みにするには、`runs show` の `failure_version` を `runs acknowledge ID --version VERSION` に渡します。

```bash
simpletuner agents templates render "$TEMPLATE_ID" --env my-environment
simpletuner agents runs jobs --env my-environment
simpletuner agents runs start --template "$TEMPLATE_ID" --job "$JOB_ID"
simpletuner agents runs show "$RUN_ID"
```

ターミナルで `simpletuner agents interact` を実行すると対話型チャットが開きます。1 ターンだけ送るには `--prompt` または `--stdin`、自動化には `--json` を使います。`--session` で会話を再開し、`--history` でメッセージ番号を確認できます。`--wait` または `--cancel-wait` でイベント待機を扱います。`--env` でそのターンの学習環境を選び、`--include-datasets` でデータセットのコンテキストを追加できます。

```bash
simpletuner agents interact --env my-environment --prompt "What is my learning rate?" --json
simpletuner agents interact --sessions
simpletuner agents interact --session "$SESSION_ID" --history
```

ターミナルのチャットでは、`/help` でコマンド一覧を表示し、`/fill` でフォームに回答し、`/switch` でチャットの環境候補を適用できます。WebUI の環境は切り替わりません。

## ローカル学習メトリクス

logging platform に **SimpleTuner (Local)** を選び、**Metrics → Training Runs** を開きます。ファイル、offline report、圧縮、API は [ローカル学習メトリクス](LOCAL_METRICS.md) を参照してください。
