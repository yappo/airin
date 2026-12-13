# 相談からコネクターで読み取る

たとえば「明日の最初の予定は何時から？」と聞くと、Mac 上のモデルが選択中の予定表の操作と対象日を提案する。送信先と引数を確認して「今回だけ許可」を押すと、取得した予定から回答し、アプリが出典欄に接続名、アカウントの目印、操作名、取得時刻を付ける。接続先が元ページを示した場合は、認証情報、クエリ、フラグメントを含まない HTTPS の参照先を最大3件表示する。リンク先は自動取得しない。拒否したときは読み取りを実行せず、取得失敗を「予定なし」とは扱わない。

## テスト用の予定表で試す

[模擬サーバー](Tests/Fixtures/mcp_calendar.py) は、指定した日の9時25分と14時50分に架空の予定を返す。実アカウント、登録、API キーは不要。標準入出力での試験は Mac 内で完結する。

1. 「新しい相談」の入力欄下部で「この Mac だけ」→「コネクターを管理…」→「追加…」を開く。
2. 接続名を「テスト予定表」、接続方法を「標準入出力」、実行ファイルを `/usr/bin/python3` にする。引数は1行目に `-B`、2行目に `Tests/Fixtures/mcp_calendar.py` の絶対パスを入力する。パッケージのルートで `pwd` を実行すると先頭に付けるパスが分かる。引用符は不要。
3. 起動内容を確認し、一覧を取得する。この段階では個々の操作を試さない。`list_events` だけを選んで「保存して相談で使う」を押す。更新用の `add_event` は選べない。
4. 「明日の最初の予定は何時から？ 内容も教えて」と入力する。質問ごとにプログラムの起動を確認し、次に読み取り先と日付を確認する。依頼していない条件が提案された場合は拒否し、入力欄に戻った依頼を修正する。許可したときは9時25分の「図書館で資料の返却」と出典を確認する。
5. 入力欄の接続名をクリックして「この Mac だけ」に戻す。管理画面の「…」から設定の見直しや登録の削除ができる。接続先で付与した権限そのものは、サービス側で管理する。

CLI で一度だけ試すときは次のように実行する。設定は保存されない。確認ごとに内容を見て許可する場合だけ `yes` と入力する。標準入出力のサーバーは一覧の確認時と相談時にそれぞれ起動する。

```sh
model="$PWD/.models/Qwen4-35B-A3B-oQ4e-mtp"
.build/release/qwen-agent connected-chat "$model" --once \
  '明日の最初の予定は何時から？ 内容も教えて' テスト予定表 \
  --read list_events --stdio /usr/bin/python3 -- -B "$PWD/Tests/Fixtures/mcp_calendar.py"
```

アプリと CLI で同じ設定を使う場合は、どちらか一方で登録する。次は CLI で登録し、一覧に表示された名前で質問してから削除する例。アカウントの目印を付けた場合は全角のかっこを含む表示名で選ぶ。`--read` は複数回指定でき、省略すると一覧を見てから操作を選べる。`--json` を付けた回答は本文の `text` と出典の `source` に分かれる。

```sh
.build/release/qwen-agent connectors add 予定表 --account 試験用 \
  --read list_events --stdio /usr/bin/python3 -- -B "$PWD/Tests/Fixtures/mcp_calendar.py"
.build/release/qwen-agent connectors list
.build/release/qwen-agent connected-chat "$model" '予定表（試験用）' '明日の最初の予定は？' --json
.build/release/qwen-agent connectors remove '予定表（試験用）'
```

HTTP 接続はアプリで「HTTP」を選ぶか、CLI で `--stdio` 以降を `--url https://example.org/mcp` のように置き換え、信頼できるサーバーの URL を指定する。必要なら `--bearer` を付け、表示された送信先を確認してから端末でトークンを入力する。対話端末で確認できない実行やパイプ入力では登録・使用・削除できない。

## 権限と保存範囲

- 既定は「この Mac だけ」。コネクターは作業フォルダのない「相談」で、選択した接続先1件に限って使う。実装、調査、検証、通常の `chat`、`AGENTS.md` やスキルの読み込みで自動接続することはない。「自動編集」を選んでも外部操作の許可にはならない。
- 設定時と質問時に接続し、操作一覧を取得する。HTTP ではこの時点で認証情報を使う。モデルには許可した操作から必要な候補を絞って提示する。読み取りの許可後にもう一度定義を照合し、設定・定義が変わった場合は停止する。接続先に渡す質問由来の値は確認した操作の引数に限る。会話全体や作業フォルダを自動添付しない。
- 読み取りは質問ごとに1回。取得した本文から次の操作を実行しない。サーバーが更新や破壊的操作を明示したものは選択できない。サーバーの説明や読み取り専用の申告は正しさを保証しない。申告のない操作も手動で登録できるため、提供元の仕様で読み取り専用と確認できたものだけを選ぶ。読み取り権限に限定した認証情報を使う。
- 標準入出力のプログラムは本人の権限で動く。アプリは登録した絶対パスと引数で直接起動し、一時ディレクトリと限定した環境変数を渡す。プロジェクトのテスト用サンドボックスは適用されず、プログラム自身によるファイル操作や通信が可能。信頼できるものだけを登録する。
- `~/Library/Application Support/Local Coding Agent/connectors.json` に接続名、目印、URL または起動パスと引数、認証の要否、許可した操作名と定義のハッシュ、接続 ID を保存する。**URL、引数、接続名に秘密情報を含めない。** Bearer トークンは保存しない。アプリでは接続先や相談を切り替えると入力を消去する。アカウントの目印は表示用で、接続先で実際に使われるアカウントは認証情報によって決まる。
- 以前の回答は相談画面に残る。接続先やトークンを切り替えると、それまでの会話を次の推論に使わない。質問、取得結果、許可画面の内容はプロジェクトの履歴や推論モニタに保存しない。モニタで一覧取得と読み取りの成否、通信時間、許可待ちの時間と回数、取得したテキスト量を確認できる。

## 対応範囲

[MCP のツール](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) を標準入出力と [Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http) の JSON・イベントストリーム応答で利用する。`server/discover` を使う 2026-07-28 と、`initialize` を使う 2025-11-25 を模擬サーバーで検査している。HTTP は HTTPS とこの Mac の `http://127.0.0.1`、`http://[::1]` に限定し、リダイレクトには従わない。認証なしと手入力の Bearer トークンに対応する。OAuth ログイン、トークンの永続化、送信や更新、サーバー側からの追加質問、バックグラウンド実行には対応していない。

入力は JSON オブジェクトで、定義にある最上位の項目だけを許可する。対応する JSON Schema は 2020-12 を基本とし、外部参照、循環参照、サーバー指定の正規表現は扱わない。`outputSchema` があるときは構造化結果を検証する。操作一覧のページは自動でたどるが、読み取り結果の次ページは取得しない。続きの印を検出したときや、テキストを上限（最大4,096トークン）で省略したときは出典欄に明示する。サーバー固有のページ形式をすべて判別できるわけではない。

`swift test` の通信試験には架空のデータを使用する。ローカルモデルを使い、アプリで同じ質問を拒否した場合と許可した場合の読み取り回数、回答、出典、モニタを照合する追加試験は、`AGENT_CONNECTOR_TEST_MODEL="$model" QWEN_AGENT_SEED=12 swift test -c release --filter connectedDiscussionOnMetal` で実行できる。

## MCP 公式試験で確かめる範囲

[公式の適合試験](https://github.com/modelcontextprotocol/conformance) 0.1.16 のクライアント向け `initialize` と `tools_call` を使う。`initialize` では 2025-11-25 の初期化に限定して HTTP 通信を検査する。`tools_call` では実際の接続処理で一覧を取得し、`add_numbers` に整数を2つ渡して結果を照合する。モデルや登録済みの接続設定は使わない。試験対象はこの2項目に限る。

以下の追加試験には Node.js と npm が必要。パッケージのルートで `swift test` を済ませてから実行する。試験用のサーバーは実行時に起動され、[試験用クライアント](Tests/AgentConnectorsTests/InteroperabilityTests.swift) はループバックアドレスにだけ接続する。

```sh
results="$(mktemp -d)"
for scenario in initialize tools_call
do
  npx --yes --ignore-scripts @modelcontextprotocol/conformance@0.1.16 client \
    --scenario "$scenario" --spec-version 2025-11-25 --output-dir "$results" \
    --command "sh Tests/Fixtures/mcp_conformance_client.sh"
done
```
