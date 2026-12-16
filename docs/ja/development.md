[Airin](../../README.ja.md) · [English](../development.md)

# コマンドラインでの使い方と開発

以降のコマンドは `Package.swift` があるフォルダで実行します。[アプリ](../../Sources/AgentDesktop)と [CLI](../../Sources/AgentCLI) は Swift と Metal で実装した[推論エンジン](../../Sources/QwenEngine)を共有しています。CLI の実行ファイル名は従来どおり `qwen-agent` です。

## CLI のビルドと実行

[セットアップ](setup.md)に従って開発環境を準備します。`model` にはアプリで選んだモデルのフォルダを指定してください。以下は `.models` に保存した場合の例です。

```sh
swift build -c release --product qwen-agent
agent=.build/release/qwen-agent
model="$PWD/.models/Qwen4-35B-A3B-oQ4e-mtp"
```

モデルがまだなければ、`python3 Scripts/fetch-model.py "$model"` でダウンロードできます。Airin は [Swift で実装したトークナイザー](../../Sources/QwenEngine/Tokenizer.swift)で語彙データを直接読み取ります。モデルの読み込み時に Hugging Face から取得した Python スクリプトを実行することはありません。

```sh
"$agent" --help
"$agent" chat "$model" --web off "午前9時15分の45分後は何時？"
"$agent" inspect "$model" Sources/AgentDesktop "ModelWorker.swift のどこでモデルを読み込んでいますか？" --web off
```

ファイルを読むだけなら `inspect`、コピーを使ってビルドやテストをするなら `verify`、ファイルを変更するなら `implement` を使います。次の例では、ファイルへの書き込みやコマンドの実行のたびに確認を求めます。

```sh
project="$(mktemp -d)"
"$agent" implement "$model" "$project" "行数を数える Python の CLI を作り、テストしてください。" --permissions confirm --web off
```

中断した作業を再開するには `"$agent" resume "$model" "$project" "" --web off` を実行します。追加の指示があれば空文字列の部分に入れます。CLI とアプリはプロジェクトの `.qwen-agent/` にある履歴を共有しています。最初のセッションは従来の場所を使います。アプリで追加のセッションを Control キーを押しながらクリックし、**Copy Session ID** で識別子をコピーできます。別セッションでも書き込み用のロックは同じフォルダで共有します。別のプロセスから再開する前に、進行中の作業を終了してください。

`implement` や `resume` に質問だけを渡すと、Airin はその発言を解釈し直します。説明だけの回答や一時的な評価と検証はプロジェクトの作業記録に追記しません。デスクトップアプリがこの Mac に別途保存した補足の会話は CLI からは参照しません。

| オプション | 指定できる値 |
| --- | --- |
| `--session UUID` | `implement` で追加のセッションを作成し、`resume` で同じ識別子を指定します。省略時は最初のセッションが対象です。 |
| `--permissions` | `standard`（初期値）、`confirm`（Always Ask）、`workspace`（Auto Edit）、`read-only`、`verify`。後ろの2つは結果が残らず、作業の再開には使えません。[操作の権限](settings.md)も参照してください。 |
| `--web` | 対話形式のターミナルでは `ask`、それ以外は `off` が初期値です。今回の依頼だけ検索やページの読み取りを許可するには、`--web-query` か `--web-url` を単独で指定します。 |
| `--guidance` | `workspace`（初期値）、`codex`、`off`。スキルを選ぶときは、スキルごとに `--skill NAME` を付けます。 |

確認が必要な操作は、対話形式のターミナルでのみ許可できます。登録済みの接続先は `"$agent" connectors list` で確認できます。[サンプルのカレンダー](connections.md)を登録してあれば、`"$agent" connected-chat "$model" Calendar "明日の最初の予定は何時から？"` で試せます。認証情報は専用の入力画面で求められたときだけ入力してください。

## プロジェクトの指示とスキル

プロジェクトのルールは `AGENTS.md` に書きます。スキルを追加する場合は、たとえば `.agents/skills/review-tests/SKILL.md` を作成し、冒頭の YAML 形式のヘッダーに続けて手順を書きます。

```markdown
---
name: review-tests
description: テストに境界値の漏れがないか確認する。
---

テストと対象のコードを読み、まだテストしていない境界値をファイル名とともに挙げてください。
```

次のコマンドで、モデルを読み込まずに指示とスキルの一覧を確認できます。必要に応じて `.` を対象のフォルダに置き換えてください。

```sh
"$agent" instructions .
"$agent" skills .
```

## 生成に関する環境変数

CLI では次の環境変数を使えます。アプリも起動時にこれらの値を読み取ります。アプリの実行ファイルに `--model DIRECTORY` を渡すと、その起動時に限り指定したフォルダを使います。

| 環境変数 | 初期値 | ほかの設定 |
| --- | --- | --- |
| `QWEN_CONTEXT_TOKENS` | `32768` | `8192`、`16384`、`65536`。Hybrid の上限は `32768` です。 |
| `QWEN_EXPERT_WEIGHTS` | `mapped` | `selected` または `hybrid` |
| `QWEN_AGENT_DECODING` | 重みの設定が `mapped` のときは `verified`、それ以外は `standard` | `standard` で投機的デコードを無効にします。`verified` は `mapped` のときだけ使えます。 |

## テストとアプリのビルド

```sh
swift test
python3 -m unittest discover -s Tests -p 'test_*.py'
zsh Scripts/package-app.sh
```

通常のテストでは、追加データや外部サービス、モデルでの推論が必要な一部の項目をスキップします。手元のモデルを読み込むテストは `AIRIN_TEST_MODEL="$model" swift test --filter existingHuggingFaceSnapshot` で実行できます。`AIRIN_TEST_DOWNLOAD=1 swift test --filter modelDownloadFromHuggingFace` は約5 MB のファイルを実際にダウンロードして検証します。性能の測定方法は[ベンチマーク](benchmarks.md)をご覧ください。

次のテストは手元のモデルで、最新の発言に応じた動作、評価中の割り込み、日時、言語、アプリの入力欄とセッション切り替えを確認します。テスト用の一時フォルダを使います。

```sh
AIRIN_INTENT_MODEL="$model" AIRIN_TURN_MODEL="$model" AIRIN_DESKTOP_MODEL="$model" \
  AGENT_LAYOUT_PREVIEWS="$PWD/.build/airin-previews" \
  swift test --no-parallel --filter 'ProjectIntentTests|ProjectWindowTests|AgentDesktopTests.LayoutTests'
```

[ビルドスクリプト](../../Scripts/package-app.sh)は [Package.resolved](../../Package.resolved) で指定したライブラリを使い、Metal シェーダーをコンパイルして `.build/Airin.app` と `.build/Airin.zip` を作ります。ZIP を展開して署名を再度検証します。一般配布用の署名と公証は別途行う必要があります。モデルや実行ログ、署名用の秘密鍵はリポジトリに含めないでください。

Airin のソースには [MIT ライセンス](../../LICENSE) を適用しています。Yams が使う [libyaml](https://github.com/yaml/libyaml/blob/acd6f6f/License) など、外部ライブラリのライセンスはアプリの `Contents/Resources/Licenses/` に収録しています。別途ダウンロードするモデルのライセンスは、[モデルカード](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/blob/b2ba2a33a33b9885ec2795ad418bcf54735499d1/README.md)に Apache 2.0 と記載されています。
