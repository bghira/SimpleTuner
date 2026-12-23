# SimpleTuner の Docker

この Docker 構成は、Runpod、Vast.ai、その他 Docker 互換ホストを含む様々な環境で SimpleTuner を実行するための包括的な環境を提供します。使いやすさと堅牢性を重視して最適化されており、機械学習プロジェクトに必要なツールとライブラリを統合しています。

## 公開イメージを取得して起動する

Docker から NVIDIA GPU を利用できる Linux x86-64 ホストで次のコマンドを実行すると、CUDA 13.2 イメージを取得して WebUI を起動できます。

```bash
docker pull ghcr.io/bghira/simpletuner:5.2.0-cu132-vast.1
docker run --gpus all -p 127.0.0.1:8001:8001 ghcr.io/bghira/simpletuner:5.2.0-cu132-vast.1
```

Docker ホストで [WebUI](http://localhost:8001) を開きます。公開されているタグは [GitHub Container Registry](https://ghcr.io/bghira/simpletuner) で確認できます。

Vast.ai ワーカーの登録時、または **GPU Workers → Configure Worker → Storage → Image profile** で **Development** を選びます。確定前にバージョンを確認してください。コンテナを再構築すると、マウントしたボリュームの外にあるファイルは削除されます。インスタンスがすでに削除されている場合は、次のレンタル時に適用されます。

`ghcr.io/bghira/simpletuner-devel:5.2.0-cu132-vast.1` — この最初のタグでは両方のリポジトリが同じ完全版イメージを提供します。以降のリリースでは標準イメージが小さくなります。

## コンテナの特徴

- Standard には学習用拡張機能に必要な CUDA コンパイラが含まれます。Development にはさらに Nsight Systems、Nsight Compute、CUDA-GDB、Compute Sanitizer が含まれます。
- Git、Git LFS、FFmpeg、SSH と CUDA 拡張に必要なコンパイラを収録。
- Python 3.12 と、プロジェクトの CUDA extra と同じ CUDA 13.2 向け PyTorch 依存関係を使用します。ビルド時点のチェックアウトをインストールします。
- Hugging Face と W&B の認証情報は実行時に環境変数から読み込みます。

## はじめに

### WSL による Windows OS 対応（実験的）

以下のガイドは Dockerengine をインストールした WSL2 ディストリビューションでテストされています。


### 1. コンテナのビルド

リポジトリをクローンし、Dockerfile のあるディレクトリに移動して Docker イメージをビルドします:

```bash
docker build --platform linux/amd64 -t simpletuner .
docker build --platform linux/amd64 --build-arg IMAGE_VARIANT=devel -t simpletuner-devel .
```

### 2. コンテナの実行

GPU 対応でコンテナを実行するには、次を実行します:

```bash
docker run --gpus all -it -p 127.0.0.1:8001:8001 simpletuner
```

Docker ホストで `http://localhost:8001` を開くと WebUI を利用できます。SSH で接続する場合は、コンテナのポート 22 をローカルポートに割り当て、公開鍵を指定します。

### 3. 環境変数

外部ツールとの連携のため、Huggingface と WandB のトークン用環境変数をサポートしています。実行時に次のように渡します:

```bash
docker run --gpus all -e HF_TOKEN='your_token' -e WANDB_API_KEY='your_token' -it -p 127.0.0.1:8001:8001 simpletuner
```

### 4. データボリューム

永続ストレージやホストとコンテナ間のデータ共有のために、データボリュームをマウントします:

```bash
docker run --gpus all -v /path/on/host:/workspace -it -p 127.0.0.1:8001:8001 simpletuner
```

### 5. SSH アクセス

上の手順でビルドしたイメージは、どのコマンドでも `sshd` を起動します。`ssh-keygen -A` で不足しているホスト鍵を生成するため、コンテナごとに固有の鍵が割り当てられます。SSH の設定と起動を省くには `SIMPLETUNER_DISABLE_SSH=1` を設定します。SimpleTuner が Vast.ai にワーカーをデプロイする場合は自動で設定されます。

ログインには公開鍵が必要です。`SSH_PUBLIC_KEY`（Vast.ai）または `PUBLIC_KEY`（Runpod）で指定するか、コンテナ内の `~/.ssh/authorized_keys` にファイルをマウントします。どちらの変数も設定しない場合は起動後に鍵を追加できます。パスワード認証は無効です。公開済みの `5.2.0-cu132-vast.1` では、公開鍵の変数を設定して `simpletuner server` を実行したときだけ SSH が起動します。

Vast.ai でこれらの設定を使うには、[Entrypoint モード](https://docs.vast.ai/guides/instances/docker-environment#launch-modes)（`args`）を選びます。SSH モードと Jupyter モードはエントリーポイントを置き換えます。Vast で `no hostkeys available` と表示された場合は、**On-start Script** に次のコマンドを追加してホスト鍵を生成し、SSH の起動を再試行してください。

```bash
mkdir -p /etc/ssh /run/sshd && ssh-keygen -A && service ssh start
```

### 6. SimpleTuner の利用

SimpleTuner は事前インストール済みです。以下のように学習コマンドを実行できます:

```bash
simpletuner configure
simpletuner train
```

設定とセットアップは [インストールドキュメント](INSTALL.md) と [クイックスタートガイド](QUICKSTART.md) を参照してください。

### イメージを GPU ワーカーとして実行

この例では SSH を無効にし、WebUI を起動せずにワーカーをフォアグラウンドで実行します。オーケストレーターの URL とワーカーの認証情報を指定します。ワーカーにはオーケストレーターへの送信接続だけが必要です。

```bash
docker run --rm --gpus all --shm-size=16g \
  -e SIMPLETUNER_DISABLE_SSH=1 \
  -e SIMPLETUNER_ORCHESTRATOR_URL \
  -e SIMPLETUNER_WORKER_TOKEN \
  simpletuner simpletuner worker
```

Vast.ai では Entrypoint モードを選び、コンテナコマンドに `simpletuner worker` を指定します。SSH と Jupyter モードではイメージのエントリーポイントが置き換わります。Runpod では Pod テンプレートに同じコマンドを指定します。

特定のマシンでストレージを借りるには、**GPU Workers → Configure Worker → Storage** を開きます。確定すると Vast.ai の課金が始まります。管理対象のワーカーでは、同じマシンで次に代替インスタンスを借りるときに新しいボリュームが接続されます。既存の未接続ボリュームも選択できます。インスタンスの再起動やコンテナの再構築では現在のマウントが維持されます。選択を解除しても課金は続きます。不要なボリュームは **Vast.ai → Volumes** で削除してください。

WebUI の **Vast.ai → Volumes** でボリュームのあるマシンの GPU を検索し、ワーカーのデプロイ時に **Store dataset copies and training caches on this volume** を有効にします。イメージは 5.2.0 です。ローカルファイルを転送するには、学習開始時に **Copy from this server** を選びます。ワーカーは承認済みのコピーと、管理対象データセットの既定または相対パスのローカルキャッシュを `/workspace` 配下の `simpletuner-data` に保存します。絶対パス、リモートストレージ、出力設定は変わりません。期限切れのコピーはワーカーのクリーンアップ時に削除されます。インスタンスを削除してもキャッシュは残ります。両方のディスクの空き容量を確認してください。Vast のボリューム料金はボリュームを削除するまで別途発生します。

CUDA 13.2 に対応するドライバーを搭載した NVIDIA ホストを使ってください。プロバイダーのデフォルトにする前に、対象の GPU でイメージをテストしてください。

## 追加設定

### カスタムスクリプトと設定

カスタムの起動スクリプトを追加したり設定を変更したい場合は、エントリスクリプト（`docker-start.sh`）を拡張してください。

このセットアップで実現できない要件がある場合は、新しい issue を作成してください。

### Docker Compose

リポジトリの `docker-compose.yml` はポート 8001 で WebUI を起動し、SSH をホストのポート 2222 に公開します。`./config`、`./datasets`、`./output` は `/workspace/simpletuner` 配下にマウントされます。リポジトリのルートで次を実行してください。

```bash
docker compose up -d
docker compose exec simpletuner /bin/bash
```

> ⚠️ WandB と Hugging Face のトークンの扱いには十分注意してください。プライベートなリポジトリでもコミットしないことを推奨します。本番用途ではキー管理ストレージの利用が望ましいですが、本ガイドの範囲外です。
---

## トラブルシューティング

### CUDA バージョンの不一致

**症状**: アプリケーションが GPU を利用できない、または GPU アクセラレーション時に CUDA ライブラリエラーが出る。

**原因**: コンテナ内の CUDA バージョンとホストの CUDA ドライババージョンが一致していない場合に発生します。

**解決策**:
1. **ホストの CUDA ドライババージョンを確認**: ホストで次を実行します。
   ```bash
   nvidia-smi
   ```
   出力右上に CUDA バージョンが表示されます。

2. **コンテナの CUDA バージョンを合わせる**: Docker イメージの CUDA ツールキットがホストの CUDA ドライバと互換であることを確認してください。NVIDIA は前方互換を提供していますが、公式互換表を確認してください。

### SSH 接続の問題

**症状**: SSH でコンテナに接続できない。

**原因**: SSH キー設定の不備、または SSH サービスが正しく起動していない。

**解決策**:
1. **SSH 設定の確認**: 公開鍵がコンテナ内の `~/.ssh/authorized_keys` に正しく追加されていることを確認します。さらに、コンテナに入って SSH サービスが起動しているかを確認します:
   ```bash
   service ssh status
   ```
2. ローカルから接続するには、コンテナのポート 22 を Docker ホストのループバックインターフェースに公開します。次に別のターミナルで `ssh -p 2222 root@127.0.0.1` を実行します。
   ```bash
   docker run --gpus all -it -p 127.0.0.1:2222:22 -e SSH_PUBLIC_KEY="$(cat ~/.ssh/id_ed25519.pub)" simpletuner
   ```

### 一般的なアドバイス

- **ログと出力**: コンテナログや出力を確認し、問題の手がかりになるエラーメッセージや警告を探してください。
- **ドキュメントとフォーラム**: Docker と NVIDIA CUDA のドキュメントを参照してください。使用しているソフトウェアや依存関係のコミュニティフォーラムや issue tracker も有用です。
