[Airin](../../README.ja.md) · [English](../setup.md)

# インストールとモデルの準備

Airin は **macOS 27** を搭載した **Apple シリコンの Mac** で動きます。ユニファイドメモリ 32 GB の M4 MacBook Air（macOS 27.2）で動作を確認しました。メモリが 32 GB 未満の機種は未検証です。

モデルの保存には、アプリ本体とは別に **35.2 GB** のディスク容量が必要です。Hugging Face から[対応バージョン](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/b2ba2a33a33b9885ec2795ad418bcf54735499d1)を入手済みなら、コピーも再ダウンロードも不要です。

oMLX で 12.8 GB の N-gram テーブルを SSD に置くと、メモリに読み込む重みは[モデルカード](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/blob/b2ba2a33a33b9885ec2795ad418bcf54735499d1/README.md)にある **22.4 GB** になります。ダウンロードするファイルにはこのテーブルも含まれます。Airin 全体のメモリ使用量は処理内容によって変わります。

## アプリを起動する

**Airin.app** が手元にある場合は「アプリケーション」にドラッグして起動します。ソースからビルドする場合は次の手順で進めてください。ビルド時にモデルはダウンロードされません。

1. Xcode 27 と Metal Toolchain をインストールし、Xcode を一度起動して初期設定を済ませます。ビルドには Python 3 も使います。動作確認には Xcode 27.2 と Python 3.9.6 を使いました。
2. ソースを圧縮ファイルで入手した場合は展開します。ターミナルに `cd` と半角スペースを入力し、`Package.swift` があるフォルダをターミナルにドラッグして Return を押します。
3. 次のコマンドを順に実行します。初回は Swift パッケージをダウンロードします。

```sh
zsh Scripts/package-app.sh
open .build/Airin.app
```

`open .build` でアプリのあるフォルダを Finder で開けます。同じ場所に `Airin.zip` も作成されます。どちらのアプリも手元の Mac でテストするための署名を付けており、Apple による公証は受けていません。

## 初めて起動したら

**Model Settings** が自動で開きます。閉じた場合は **Set Up Model…** を押してください。

![Model Settings で手元のフォルダを選ぶか、モデルをダウンロードする](../images/settings.png)

- **モデルが手元にある場合**は、**Choose Folder…** を押し、`config.json`、`tiktoken.model`、7つの `.safetensors` ファイルが入ったフォルダを選びます。Hugging Face のキャッシュを使う場合は、`snapshots/` の下にあるリビジョンごとのフォルダを選びます。隠しフォルダのパスは ⇧⌘G で入力できます。Airin は元のファイルを変更せずに内容を確認します。
- **これから入手する場合**は、**Download…** を押し、空き容量に余裕のあるディスクで保存先を選んで **Download** を押します。Hugging Face から[指定のファイル](../../Sources/QwenEngine/model-manifest.json)を取得し、選んだ場所の `Qwen4-35B-A3B-oQ4e-mtp` フォルダに保存します。**Pause Download** で一時停止し、**Resume Download** で再開できます。アプリを終了した場合は、同じ保存先を指定すると続きからダウンロードできます。

確認が終わったら **Done** を押します。次回からは同じフォルダが選ばれ、オフラインでも使えます。**New Chat** を選び、「午前9時15分の45分後は何時？」と入力して ⌘Return を押します。最初の質問を送ったときにモデルを読み込みます。「午前10時」と返ってくるか試してみてください。

## 更新と移動

アプリを更新するときは、Airin を終了してからアプリだけを入れ替えます。モデルを移動したときは **Settings…**（⌘,）で移動先を選び直してください。アプリを削除しても、モデルとプロジェクトはディスクに残ります。

[プロジェクトとチャットの使い方](guide.md) · [設定](settings.md) · [困ったときは](troubleshooting.md)
