# Local Coding Agent

M4 MacBook Air 上で Qwen4-35B-A3B-oQ4e-mtp を動かす macOS アプリ。「実装」では依頼された言語でソースを書き、ビルドと動作確認を行う。「相談」では、予定の整理、メモの集計、文章の作成などを続けて依頼できる。CLI と SwiftUI アプリは同じ Swift＋Metal 推論エンジンを使う。

ビルドと実行には、プロジェクトのコマンド名と引数を渡せる。たとえば Python なら `python3 -m py_compile main.py` で構文を確認し、`python3 main.py` に入力を渡して検証する。ビルドでは引数配列の先頭にコマンド名を置くこともできる。同じビルドで複数の入力を試すときは、実行に一度成功すると次回から実行コマンド名を省略できる。再ビルドすると実行コマンドの記録は消える。コンパイラやインタープリタは Mac に導入済みのものを使う。明示したコマンドは作業ファイルのコピー上で動き、ビルド成功時のファイルは作業フォルダの `.qwen-agent/build-…/` に保存される。

同梱アプリでPython、JavaScript、C、Swift、Perl、Go、Rubyの7件を空のフォルダから新規実装し、それぞれ25件の外部検査に合格した。常駐試験ではPythonライブラリと単体テストも作成し、失敗したテストの修正と再実行を確認した。[課題ごとの速度と動作検査](PERFORMANCE.md)

## 初版の受け入れ結果

M4 Air 32 GB、Xcode起動中、全40層をGPUに割り当てた署名済みのモデル同梱アプリで検証した。新規実装は32K枠を使い、空の作業フォルダと日本語の依頼から開始した。各回で通信を禁止し、モデルが作った実行ファイルを別プロセスで採点した。事前の合格条件は各課題4/5以上。[初回15件の集計](.runs/first-release/reconciled/new-projects/summary.json)・[配布バイナリと成果物の照合結果](.runs/first-release/verified.json)

| 新規実装 | 合格 | 合格時の所要時間の中央値 | 最長 |
| --- | ---: | ---: | ---: |
| 拡張子別ファイル集計 | 5/5 | 11分25秒 | 12分34秒 |
| CSVのカテゴリ別金額集計 | 5/5 | 14分37秒 | 37分04秒 |
| JSONファイルに保存するタスク管理 | 4/5 | 7分26秒 | 9分37秒 |

タスク管理の4回目は起動から8分34秒でmacOSのメモリ圧迫が警告になり、外部採点の前に監視処理が停止した。その時点の実行ファイルは停止後の外部検査に合格した。同じ乱数・設定で改めて空のフォルダから実装した追試も10分20秒で合格した。元の15件ではこの中断を1件として数えた。 [中断時のメモリ記録](.runs/first-release/new-projects-final/system.jsonl)・[中断時の実行ファイルの採点](.runs/first-release/tasks-4-interrupted-binary.json)・[独立した追試](.runs/first-release/reconciled/supplemental-replay/summary.json)

初回に完了した14件では、生成トークン総数を生成時間の合計で割った速度が10.67 tok/s、入力処理は11.51 tok/sだった。新規実装のうち3件で、モデルは自分が書いたプログラムのコンパイルエラーを診断して修正した。壊れたソースから始める別の8Kの復旧試験も2/2合格。 [復旧試験の集計](.runs/first-release/reconciled/repair/summary.json)

配布アプリの生成中に「依頼内容」を開閉でき、その間にも生成表示が1,152から1,280トークンに進んだ。同じエンジンのCLIではソースを作成した直後に停止要求を送り、0.17秒で停止した。停止中に作業者が追記したコメントを保ち、元の依頼のまま再開し、2分13秒でビルドと実行を完了した。ソースへのエージェントの書き込みは停止前の1回で、正常入力と引数を省いた場合の両方が外部検査に合格した。アプリ画面で「停止」「再開」を押す操作は、Macの画面ロックにより未確認。 [停止・再開の実機記録](.runs/first-release/cli-interruption/verified.json)

## ビルドと起動

Xcode の macOS SDK と Metal Toolchain を使用する。ここでの作業ディレクトリはパッケージのルート。

```sh
swift test
swift build -c release
model="$PWD/.models/Qwen4-35B-A3B-oQ4e-mtp"
uvx --from huggingface-hub hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --revision b2ba2a33a33b9885ec2795ad418bcf54735499d1 --local-dir "$model"
python3 Scripts/check-model.py "$model"
zsh Scripts/package-app.sh "$model"
open ".build/Local Coding Agent.app"
```

アプリで作業フォルダを選び、作りたい CLI の動作を入力して「実装を開始」を押す。モデル同梱時はアプリが自動で開く。開発中は `zsh Scripts/package-app.sh` でモデルを含まない `Local Coding Agent (Development).app` を作り、画面からモデルフォルダを選べる。同梱用スクリプトは同一 APFS ボリューム上で重みをクローンし、署名の検証が済んだアプリを配置する。

ターミナルからウィンドウに依頼を渡すこともできる。`open -n ".build/Local Coding Agent.app" --args --workspace "$workspace" --request '整数を合計する Swift CLI を作って実行確認してください。'` の `$workspace` に既存の作業フォルダを指定する。`--workspace` だけなら、そのフォルダを開いて入力を待つ。

### 相談する

サイドバーで「相談」を選んで入力し、「送信」または ⌘Return で送る。続けて送ると直前までのやりとりを引き継ぎ、新しい入力だけを読み込む。回答は生成中から表示される。作業フォルダは不要で、ファイル操作、カレンダーの更新、メール送信などのツールは呼び出さない。

相談の履歴はウィンドウ内でのみ使う。「新しい相談」を押すと履歴が消える。実装を開始したとき、モデルや推論設定を変更したとき、回答の生成を中断したときも、次の相談は新しい会話として始まる。ターミナルからは `open -n ".build/Local Coding Agent.app" --args --chat '夕食の献立を考えてください。'` で起動できる。

CLIでは、同じ呼び出しに渡した引数を順番に一つの会話として処理する。モデルのパスの直後に `--json` を付けると、各回答と処理時間を1行ずつ出力する。

```sh
.build/release/qwen-agent chat "$model" \
  '10時から11時に打合せ、13時から14時に面談があります。9時から17時の空き時間を教えて。' \
  '面談が15時まで延びたので、空き時間を更新して。'
```

### 実装する

```sh
workspace="$(mktemp -d)"
QWEN_AGENT_DECODING=verified .build/release/qwen-agent implement "$model" "$workspace" \
  '第1引数のディレクトリ内のファイルを拡張子ごとに数え、JSONで返すPythonプログラム count.py を作って実行確認してください。'
python3 "$workspace/count.py" "$workspace"
```

各作業フォルダの `.qwen-agent/` に依頼、生成設定、ツールの引数と結果、変更差分、ビルド・実行の出力、最後にビルドできた実行ファイルを保存する。アプリで実行中に「指示を送る」と、作業済みファイルを引き継いで次の操作に反映する。中断後は同じフォルダで `qwen-agent resume "$model" "$workspace" ''` を実行する。最後の引数に追加の指示も渡せる。

初期の文脈長は32,768トークン。アプリでは8K・16K・32Kに加え、全層GPUと「選ばれた8個を転送」で64Kも選べる。64Kのときは起動時と処理中にメモリの余裕を確認する。CLIでは `QWEN_CONTEXT_TOKENS=16384` のように指定する。この枠をシステム指示、依頼、履歴、生成中の応答が共有する。応答は実際の残り枠まで生成できる。ツール呼び出しが閉じる前に文脈を使い切った場合は、途中の操作を実行せず、記録からやり直す。アプリには入力処理中と応答生成中それぞれの速度（tok/s）が表示される。入力と生成の測定時間・速度、生成したトークン数、最長の応答、文脈使用量、履歴を読み直した回数、観測したMetal確保量は `.qwen-agent/metrics-*.json` に保存する。生成128トークンごとの累積秒数から、ツールや入力処理を除いた区間速度も確認できる。

同じ記録の `sampledPeakProcessFootprintBytes` は依頼中に観測したプロセスの物理フットプリントの最大値、`processLifetimePeakFootprintBytes` はmacOSがプロセス起動から記録した最大値。GPUから参照するファイルの重みも使うため、開発中のメモリの余裕を調べるときは `Scripts/monitor-mac.swift` でMac全体の固定メモリ、圧縮メモリ、圧迫状態、スワップも併せて記録する。これらの指標は個別に比較する。

「専門家の重み」は初期設定の「すべてGPUに割り当てる」と「選ばれた8個を転送」から選べる。後者では、各トークンの各層でモデルが選んだ8個の専門家について、量子化した重みとスケール・バイアスをファイルから共有Metalバッファへコピーする。CLIでは `QWEN_EXPERT_WEIGHTS=selected` で同じ方式を指定できる。実際に使った設定は作業フォルダの `.qwen-agent/configuration-*.json` に記録する。

全層をGPUに割り当てると、アプリの「検証付き先読み」を使用できる（初期設定はオン）。直前の履歴や同梱のMTP層から続きを予測し、モデル本体が各位置で選んだトークンだけを確定する。CLIの `implement`、`resume`、`chat` は全層GPUなら初期設定で `verified` を使う。重みの一部を転送する設定では `standard` を使う。以前のCLIで先読みを使わずに実装した結果を再現する場合は、`QWEN_AGENT_DECODING=standard` を指定する。両方式とも温度1、上位20語、累積確率0.95を使う。乱数からトークンを選ぶ手順が異なるため、実行を再現する際はシードと生成方式をそろえる。実装時には実際の方式を作業フォルダ内の設定ファイルに保存する。[速度と照合結果](PERFORMANCE.md)

アプリで同じモデルを使って実装を繰り返す場合、先読みが有効なら、組み込みの共通指示とツール定義を読み終えたところまでの状態をメモリ内に1件だけ保持する。個別の依頼、作業フォルダの指示、生成結果はこの状態に含めない。計測記録では、再利用した入力を `cachedInputTokens`、実際に読み込んだ入力を `inputTokens` として区別し、保存・復元時間を `prefixCaptureSeconds` と `prefixRestoreSeconds` に記録する。


## M4 MacBook Air 32GB での実測

読み取り専用の重みを共有する変更の前に、Xcodeを開いたままQwen4を1個だけ読み込み、実装と日本語の相談を1件ずつ30分55秒繰り返した。モデル本体が確定した出力は**30.38から43.03 tok/s**に向上し、後半は43.01 tok/sだった。実装5件と相談10問を4周する時間は、入力処理やビルドも含めて29分35秒から20分30秒に短縮した。外部採点の時間は両方から除いている。

同梱アプリのJavaScriptは2回で54.60 tok/s。7言語合計は45.79 tok/sだった。日本語相談5問はCLIで55.26 tok/s。乱数の初期値を変えると空き時間の合計を誤った。**単発では50を超えたが、連続生成では50を維持できていない。** 追加学習や言語ごとのモデル切り替えはしていない。[同梱版の比較と再測定の手順](PERFORMANCE.md)・[測定結果](Benchmarks/m4-verified-throughput.json)

その後、会話をしばらく休んで再開した際のメモリ圧迫に対処した。全層GPUで64Kを選び、20ファイルを含む入力64,110トークンを8分37秒で処理し、冒頭の照合番号を正しく答えた。1問目の回答生成は42.34 tok/s、続けて質問した際は36.62 tok/sだった。[64Kの測定と制限](PERFORMANCE.md)・[測定記録](Benchmarks/m4-shared-mapping.json)

### Xcode起動中のメモリと生成速度

同じ8K枠で158トークンの依頼を入力し、512トークンを生成した。各方式は新しいプロセスで始め、続けてモデルを保持したまま同じ入力をもう一度与えた。表の速度は各回の最後の256トークンで測った。全6回で出力テキストが一致し、メモリ圧迫警告とスワップ増加はなかった。 [比較結果](.runs/throughput-m4/comparison.json)

| 専門家の重み | Metal確保量 | Mac全体の固定メモリの観測値¹ | 初回の生成後半 | 再利用時の生成後半 |
| --- | ---: | ---: | ---: | ---: |
| 全40層をGPUから直接参照 | 19.35 GiB | 21.49 GiB | 18.99 tok/s | 20.50 tok/s |
| 30層を直接参照、10層は転送 | 15.14 GiB | 17.30 GiB | 15.51 tok/s | 16.72 tok/s |
| 全40層で選ばれた重みを転送 | 2.48 GiB | 4.68 GiB | 12.61 tok/s | 13.27 tok/s |

¹ macOSの `Pages wired down`。全層GPUの回はプロセス終了間際の2標本、ほかの2方式は実行中の標本の最大値。全層GPU終了直後のMac全体の固定メモリは約2.1 GiBだった。各プロセスでOSが計上した物理フットプリントのピークは0.35〜0.36 GiBだった。 [システムの時系列](.runs/throughput-m4/system-vm.jsonl)

Xcodeを開いたまま、署名済みのモデル同梱アプリを各回新規起動し、同じ依頼・乱数で空のフォルダからタスク管理CLIを作らせた。両方式とも3,080トークンを生成して17回のツール操作を行い、SwiftコードのSHA-256が一致し、外部の動作検査に合格した。各方式1回の実測。 [自走試験の比較](.runs/throughput-m4/desktop/results.json)

| 専門家の重み | 生成速度 | 起動から外部検査まで | Mac全体の固定メモリの観測ピーク | プロセスのディスク読み込み観測値 |
| --- | ---: | ---: | ---: | ---: |
| 全40層をGPUから直接参照 | 12.07 tok/s | 7分23秒 | 21.54 GiB | 21.95 GiB |
| 30層を直接参照、10層は転送 | 5.02 tok/s | 15分28秒 | 17.52 GiB | 56.37 GiB |

連続試験は通算23分02秒で停止。10層転送の2回目を起動して約10秒後にmacOSのメモリ圧迫レベルが警告（2）に達した。警告時のMac全体の固定メモリは6.45 GiB、圧縮メモリは13.88 GiB。試験中のスワップ使用量の最大増加とスワップアウトはともに0だった。実装課題で速かった全層GPU方式を標準にする。今回の8K枠で実際に使った文脈は4,796トークン。30分連続で使える容量の上限は未確定。 [停止時のシステム記録](.runs/throughput-m4/desktop/system.jsonl)

12月10日、Xcodeを開いたM4 Air 32 GBで、8K枠・全40層GPUのモデルを一度だけ読み込んで同じSwift課題を繰り返す30分試験を実施した。通常の読み込みは依頼開始から7.8秒でmacOSのメモリ圧迫警告に達した。その時点でMac全体の固定メモリは16.10 GiB、圧縮メモリは7.73 GiBだった。初回だけ層ごとに処理する計測版と、Metalに重みの常駐を要求する計測版でも警告が発生した。

重みを4 MiBずつGPU専用バッファに転送する計測版では、依頼開始から5分59秒後、24層の処理完了を記録した後に警告が出た。この時のMac全体の圧縮メモリは14.67 GiB、空き物理ページは0.26 GiBだった。各試行ともスワップアウトは0ページ。計測アプリの終了後、メモリ圧迫は平常に戻った。新規実装・ビルド・動作確認の完了は0件で、全層常駐時の余裕と30分後半の生成速度は未測定。 [試行別集計](.runs/resident-mapped/results.json)・[GPU専用バッファの時系列](.runs/resident-mapped/private-series/system.jsonl)

上の7分23秒はアプリの起動要求から外部検査の合格までで、7.8秒はアプリ内で依頼を受け付けてから警告まで。後者も起動要求から測ると約56秒だった。GPU読み込み直前の標本をそろえると、Mac全体の圧縮メモリは成功時3.44 GiB、警告時7.57 GiBで、固定メモリはそれぞれ2.09 GiBと2.25 GiB。依頼・乱数・モデルのリビジョン・設定は一致した。 [時刻とメモリの対照](.runs/resident-control/historical-comparison.json)

成功時と同じ同梱モデルのパス、通常のMetal読み込み、8K枠にそろえた再試験は、依頼受付から9.43秒で警告に達した。投影重みのファイルキャッシュを1.77 GiBから15.80 GiBに増やした対照試験でも9.44秒で警告に達した。どちらもXcodeが起動し、スワップアウトは0ページだった。成功と停止の間にSafariのWebKitプロセスが9個起動し、再試験後の `top` では合計約5.7 GiBを使用していた。個別のアプリの使用量は過去の試行では記録していない。 [対照試験の集計](.runs/resident-control/diagnosis.json)・[起動時刻と所有アプリ](.runs/resident-control/webkit-owners.json)

### Safari終了後に全40層をGPUに載せて実装を繰り返した結果

Xcodeを開いたM4 Air 32 GBで、通常のMetal読み込みと同じ同梱モデルを使った。計測版はモデルの再利用と各トークンの生成時間を記録する。8K枠で最初の128トークンを生成した時点から33分47秒、うち33分34秒が実装課題の実行時間だった。モデルの初期化は1回。同じ日本語の依頼と乱数を使い、空のフォルダから毎回タスク管理CLIを実装した。6回ともソース作成、ビルド、実行に続き、別プロセスでの保存状態の引き継ぎと未知のIDのエラー処理を含む外部検査に合格した。実際に使った文脈の最大は4,796トークンだった。 [試行別集計](.runs/resident-control/safari-closed/results.json)

| 常駐開始からの時間 | 区間内の生成トークン | 生成中の速度 | 入力処理・ビルド・検査を含む経過時間あたり |
|---|---:|---:|---:|
| 0〜15分 | 9,112 | 14.63 tok/s | 10.12 tok/s |
| 15〜30分 | 7,218 | 12.25 tok/s | 8.02 tok/s |
| 30分〜33分47秒 | 2,022 | 11.62 tok/s | 8.90 tok/s |

Metal確保量は19.35 GiB。15〜30分の生成中に採った290標本では、Mac全体の固定メモリは中央値21.42 GiB、最大22.00 GiB、macOSの空き率は中央値24%、最低21%だった。同じ標本で空き物理ページの中央値は0.20 GiB、最小は0.08 GiB。ファイル由来のページは中央値4.77 GiBだった。約2秒間隔の観測でメモリ圧迫は全期間平常、スワップ使用量の増加とスワップアウトはともに0。追加で何GiBを割り当てられるかは測っていない。 [Mac全体の時系列](.runs/resident-control/safari-closed/system.jsonl)

### 専門家の重みと生成速度

文脈枠4,096で同じ39トークンを入力し、モデルを保持したまま32トークンの生成を2回測った。どちらの方式も、初手で語彙248,320件のスコアが既存エンジンの記録とビット単位で一致し、続く日本語課題で選んだ32トークンは2回とも参照実装と一致した。

| 専門家の重み | Metal確保量 | 1回目の生成速度 | 2回目の生成速度 |
| --- | ---: | ---: | ---: |
| すべてGPUに割り当てる | 19.35 GiB | 20.15 トークン/秒 | 21.16 トークン/秒 |
| 選ばれた8個を転送 | 2.48 GiB | 3.98 トークン/秒 | 13.09 トークン/秒 |

両方とも初手を照合した後に計測した。2回目は同じ入力を再利用しており、ファイルキャッシュの状態はOSに任せている。Metal確保量に、CPU側で読み込まれた重みのページは含まれない。システム全体のスワップは両試験を通して増えなかった。 [全重みでの実測](.runs/selected-experts/mapped-bench.jsonl)・[選択した重みでの実測](.runs/selected-experts/selected-bench.jsonl)

モデル同梱アプリでタスク管理CLIをゼロから実装した試験では、選択転送が49分34秒、以前の全重み方式が5分23秒だった。同じ依頼・乱数・32K枠で、生成したSwiftソースのSHA-256、ツール呼び出し17回、実際の文脈使用量4,796トークンが一致し、どちらも外部検査に合格した。選択転送のMetal確保量は3.61 GiB、全重み方式は20.48 GiB。短い入力を繰り返す生成ベンチマークより、この課題での速度差が大きかった。 [選択転送の試行](.runs/selected-experts/coding/20261209T092157.737864Z/trials.jsonl)・[以前の同一課題](.runs/release-validation/20261209T032816.018152Z/trials.jsonl)

### 文脈が埋まったときの速度

注意層ではモデルが選ぶ512ブロックを時系列順に並べ、2,048位置と直近の未完成ブロック（最大3位置）の重みを計算する。各レーンが加算する順序は元の実装と同じ。既にBF16に丸めたキーと値を16ビットでキャッシュする。10層分のキャッシュは64Kでも以前の32K枠とほぼ同じ容量になる。

全専門家をGPUに割り当て、同じSwiftソースと依頼を与えて96トークンを生成した。下表は旧版と配布版それぞれのコンパイル済みMetalライブラリをCLIから実行した各1回の実機測定。文脈枠は全件8,192トークン。両方の入力で生成したテキストが一致し、注意層の11位置で比較した45,100個の出力値も一致した。 [測定値](.runs/context-speed/aot-comparison.json)

| 実入力 | 変更前の入力 tok/s | 変更後の入力 tok/s | 変更前の生成 tok/s | 変更後の生成 tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 145 | 8.11 | 8.34 | 20.51 | 20.62 |
| 4,059 | 18.77 | 19.43 | 15.73 | 17.68 |

全層GPU・8K枠で8,118トークンのSwiftソースを実際に入力した。読み込みは405.53秒（20.02 tok/s）。末尾の質問に対して、冒頭に一度だけ書いた値を完全一致で返した。回答10トークンの生成は0.56秒（17.83 tok/s）で、スワップ増加はなかった。 [実入力と回答](.runs/context-speed/mapped-real-8k.jsonl)

モデルの読み込み方法を変える前の段階検査では16ビットキャッシュの全層GPU方式が8Kを通過し、16KでmacOSがメモリ圧迫を通知した。40層中10層だけ専門家の重みを転送する実験では、4,059トークンを読んだ後の生成は13.70 tok/sだったが、別プロセスの容量検査では8Kの準備中にメモリ警告で停止した。その後に行った全層GPUの64K実入力試験は[最新の測定記録](PERFORMANCE.md)に記載した。 [全層GPUの容量検査](.runs/context-speed/mapped-capacity.jsonl)・[10層転送の実入力](.runs/context-speed/hybrid-staging/190.json)・[10層転送の容量検査](.runs/context-speed/hybrid-capacity.jsonl)

改善版のモデル同梱アプリでも、同じ依頼と乱数でタスク管理CLIを新規実装した。8K枠のうち4,796トークンを使い、1,716トークンの入力は14.14 tok/s、3,080トークンの生成は12.41 tok/sだった。生成したSwiftコードは従来版と完全一致し、外部検査に合格した。起動から検査完了までは7分07秒で、以前の全層GPU・32K枠での5分23秒を上回った。依頼開始から設定を記録するまでが今回47.82秒、以前0.97秒で、起動後の処理でも差があった。今回の1試行で課題全体の高速化は確認できていない。 [同じ課題の実測比較](.runs/context-speed/app-comparison.json)

### 新規コードを実装する試験

以前の版は文脈長8,192、1回の応答上限4,096で、アプリからの新規実装は15回中13回合格した。CSV課題の2回は最初のツール呼び出し前に応答上限に達した。そのうち1回を同じ依頼・乱数・モデル・ツール定義で実行し直すと、4,130トークンの応答を生成してコードを書けた。変更後のCLIで文脈長だけを切り替えた結果は次のとおり。時間にはロード、生成、ファイル操作、ビルド、実行、外部検査を含む。[旧版の15試行](.runs/delivery/20261208T232005.685522Z/summary.json)・[3設定の全測定値と作業フォルダ](.runs/context-comparison/comparison.json)

| 文脈長 | CSVの外部検査 | 完了まで | 最初のツールまで | 履歴の読み直し | Metalの確保量 | システム全体のスワップ増減 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 合格 | 27分09秒 | 6分50秒 | 2回 | 19.51 GiB | −24 MiB |
| 16,384 | 合格 | 39分16秒 | 8分15秒 | 1回 | 19.83 GiB | −64 MiB |
| 32,768 | 合格 | 20分46秒 | 7分21秒 | 0回 | 20.48 GiB | 0 MiB |

このCSV試行では32Kで履歴を読み直さずに完了し、8Kから増えたMetalの確保量は990 MiBだった。文脈を広げると、その後のモデルの操作や生成量も変わる。表は同じ依頼を各設定で1回ずつ実装した結果で、処理速度の平均値ではない。

32Kを初期値とするモデル同梱アプリで、旧版と同じ15件の乱数・依頼を再実行した。全試行で空の作業フォルダを使い、アプリと子プロセスの通信を禁止した。15件ともアプリ自身が書いたプログラムで外部検査に合格した。文脈の最大使用量は25,227トークンで、履歴の読み直しは全試行を通じて0回。以前停止したCSVの2件で、最長の応答はそれぞれ4,130と10,899トークンだった。[合否と時間](.runs/release-validation/20261209T032816.018152Z/summary.json)・[乱数・アプリのハッシュ・全試行の記録](.runs/release-validation/20261209T032816.018152Z/trials.jsonl)

| 新規実装の課題 | 旧版の合格 | 32K版の合格 | 32K版の所要時間（中央値） | 32K版の最長 |
| --- | ---: | ---: | ---: | ---: |
| CSVの金額集計 | 3/5 | 5/5 | 16分01秒 | 48分07秒 |
| JSONタスク管理 | 5/5 | 5/5 | 6分41秒 | 7分44秒 |
| ディレクトリの拡張子集計 | 5/5 | 5/5 | 10分11秒 | 10分23秒 |

### このMacで使える文脈長の測り方

開発用の段階試験は、同じモデルの重みをMetalに保持し、文脈長を変えて推論セッションを順番に作る。各層で実際に入力から計算したキーと値を複製して10層分の注意キャッシュを書き込み、各層の末尾位置の計算と5秒間の保持を確認する。次の段階を確保するとMetal推奨作業量まで2 GiBを切る場合、メモリ圧迫レベルが通常値を外れた場合、スワップが開始時より256 MiBを超えて増えた場合、熱状態がserious以上になった場合に終了する。2 GiBは今回選んだ余裕で、Appleが返す推奨作業量は性能への影響を見積もる目安である。[Appleの説明](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize)

実入力試験では、指定した長さに近いSwiftコードを先頭から順に処理し、序盤に一度だけ登場する識別文字列を再現できるかを調べる。同じ識別文字列に対する短い入力も比較し、入力全文・計算時間・採点結果を保存する。段階試験で合格した長さだけを使い、モデル読み込み前にメモリ圧迫・温度・スワップを1分間確認する。

選ばれた8個の専門家だけを転送する方式では、4,096から65,536まで2,048トークン刻みの全31段階が通った。32KでのMetal確保量は3.61 GiB、64Kで4.90 GiBで、約54分間の試験中に圧迫警告・スワップ増加はなかった。各段階で35トークンを実際に推論し、そのキャッシュを複製して末尾の計算まで検証した。 [段階ごとの記録](.runs/selected-experts/capacity.jsonl)

同じMacで、65,457トークンのSwiftソースを先頭から読み、序盤に一度だけ出現する12文字の値を末尾の質問に対して完全一致で返した。読み込みは3時間13分53秒、回答生成は約3秒、Metal確保量は4.90 GiB。スワップ増加は0で、熱状態は全観測でnominalだった。短い対照入力156トークンでも同じ値を返した。64Kのアプリ設定は起動時と推論中にも同じOSの停止条件を確認する。 [実入力と回答の記録](.runs/selected-experts/retrieval-64k.jsonl)・[入力したSwiftコード](.runs/selected-experts/retrieval-64k.prompt.txt)

全専門家をGPUに割り当てた以前の試験では、最初の32Kで全キャッシュへの書き込み中にmacOSのメモリ圧迫レベルが2（警告）になり、試験を終了した。その時点のMetal確保量は19.95 GiB、システムのスワップは開始時と同じ649.81 MiB。終了後の圧迫レベルは1に戻った。この試験では64Kの段階に到達しなかった。[段階ごとの記録](.runs/m4-long-context-capacity.jsonl)・[終了後のOSの状態](.runs/m4-after-capacity-stop.txt)

このMacが報告したMetal推奨作業量は24.96 GiB。キャッシュを32ビットで保存していた時点の32Kのアプリ実測と当時の配列形状から計算したMetal確保量は64Kで21.77 GiB、128Kで24.34 GiB。推奨値の範囲内でもOSの警告が先に出たため、これらは容量の見積もりとして扱う。当時の全層GPU設定の上限は32K。現在は全層GPUのまま64Kを選べる。

12月9日の追試では、重みの割り当てを保持して文脈長だけを変えた。1Kから始めた1回目は4,096で10層の末尾計算と5秒保持に合格し、6,144でOSのメモリ警告が出た。細かい刻みで調べるために同じ条件から始めた別の回は2,048で警告が出た。別プロセスで実際のSwiftコードを読ませると、941トークンと4,030トークンの両方で、序盤に一度だけ現れる文字列が完全一致した。4,030トークンの読み込みは200.77秒、回答の生成まで201.37秒。サンプリング期間のスワップ増加は0だった。[容量検査](.runs/context-frontier/retained-capacity.jsonl)・[別の回](.runs/context-frontier/refined-capacity.jsonl)・[実入力の記録](.runs/context-frontier/retained-4k.jsonl)

連続入力の試験では、5,632トークンまで本物の入力を計算した後、容量変更時に置き換えたキャッシュのメモリも確保量に残ることを検出して測定を打ち切った。小容量の回帰試験では旧バッファの解放を確認した。解放範囲を広げた版の実モデル追試は最初の4Kの準備中にOSが警告を出して停止した。この系列から最大容量を決定することはできない。以前のアプリ試験で使われた最大25,227トークンは別条件での実績として残る。[連続入力](.runs/context-frontier/real-frontier.jsonl)・[旧バッファの検出](.runs/context-frontier/real-frontier-pooled.jsonl)・[最終の停止理由](.runs/context-frontier/real-frontier-scoped.jsonl)・[停止後のOSの状態](.runs/context-frontier/after-stop.txt)

```sh
reports="$(mktemp -d)"
export QWEN_CONTEXT_PROBE_MODEL="$model"
# 全層GPUで測る場合は mapped を指定する
export QWEN_EXPERT_WEIGHTS=selected
QWEN_PROBE_START=4096 QWEN_PROBE_STEP=2048 QWEN_PROBE_END=65536 \
  QWEN_CONTEXT_PROBE_OUTPUT="$reports/capacity.jsonl" swift test -c release --filter stagedLongContextCapacity
tokens="$(python3 -c 'import sys,json; print(max(r["context_tokens"] for l in open(sys.argv[1]) if (r:=json.loads(l))["stage"]=="passed"))' "$reports/capacity.jsonl")" &&
  QWEN_RETRIEVAL_CONTEXT_TOKENS="$tokens" QWEN_COMPLETED_CAPACITY_REPORT="$reports/capacity.jsonl" \
  QWEN_RETRIEVAL_PROBE_OUTPUT="$reports/retrieval.jsonl" swift test -c release --filter genuineCodeRetrieval
```

### 実装・実行と推論精度

日本語の依頼を一度与え、プロセスの通信を禁止した状態で、モデル自身が空のフォルダに拡張子集計 CLI を書き、ビルドして実行した。所要時間は6分24秒、最初のツール呼び出しまで3分00秒。完成したバイナリは、空フォルダ、再帰、日本語のファイル名、拡張子の大小文字・拡張子なし、循環シンボリックリンクを含む外部検査に合格した。[生成されたコード](.runs/offline-coding/20261208T180739.190993Z/extensions-1/main.swift)・[試行記録](.runs/offline-coding/20261208T180739.190993Z/trials.jsonl)

別の復旧試験では、存在しない `String.characterCount` を使った Swift ソースを与えた。モデルは指示どおり元のファイルを先にビルドし、エラーを読んで修正・再ビルドし、空文字や絵文字を使って実行した。モデルに見せていない結合文字・CRLFを含む外部検査にも合格した。所要時間は3分16秒。[実際の診断と修正記録](.runs/compiler-recovery/20261208T181722.191365Z/repair-1/.qwen-agent/events.jsonl)・[採点結果](.runs/compiler-recovery/20261208T181722.191365Z/summary.json)

同じ復旧課題を同梱アプリで別に2回行うと、どちらもビルドと実行には成功したが、CRLF で終わる入力の文字数を誤った。失敗した入力と期待値を渡して再開する試験でも、この誤りは残った。画面の完了表示はモデルが実施したビルド・実行に基づくため、未検査の入力まで仕様に合うかは外部試験で判定している。[復旧課題の追試](.runs/repair-repeats/20261208T230928.474036Z/summary.json)・[再開試験](.runs/automatic-feedback/summary.json)

この2件の記録では、モデルがCRLFの検査に使った入力は、実際には末尾に改行のない `ab` だった。実行ツールで末尾の改行を明示できるようにし、改行形式を指定した場合は、実際に渡したバイト数と末尾の改行形式をモデルに返すよう変更した。同じ依頼・乱数・8K枠を使った再試験では、2件ともコンパイルエラーを確認し、モデル自身が修正・再ビルドした。どちらもCRLFで終わる入力を実際に試し、外部検査に合格した。 [再試験の記録](.runs/first-release/repair-release/trials/20261210T002441.650076Z/summary.json)

この変更を入れた最初の候補は、新規実装で拡張子集計5/5、CSV集計3/5、タスク管理5/5だった。CSVの1件は同じ入力の改行をLFからCRLFに変えると終了コードが0から2に変わった。もう1件はCRLFの問題を再現した後、40回の応答上限に達した。 [15件の成績](.runs/first-release/new-projects/trials/20261210T003631.558834Z/summary.json)・[改行だけを変えた実行結果](.runs/first-release/csv-1-line-endings.json)

次の候補は初期のツール説明を過去15/15の版とそろえ、指定した改行に変換する箇所が入力になかったときに、実際のバイト数と末尾を改行で終える方法を返す。復旧課題を同じ乱数で再実行したところ、2件とも実際のコンパイルエラーを修正し、CRLFで文字数がずれる実行結果を見て再編集し、外部検査に合格した。所要時間は32分01秒と26分53秒。 [復旧2件の全記録](.runs/first-release/repair-final/trials/20261210T040146.239237Z/trials.jsonl)

別の短い日本語入力（46トークン）では、初回のモデル初期化から最初の予測まで13.95秒、その後の生成は19.14トークン/秒（64トークン）。同じモデルをメモリに保持し、会話の状態をリセットして同じ入力を処理すると、最初の予測まで1.94秒、生成は21.35トークン/秒で、64個のトークン列も一致した。Metal が報告した確保量はどちらも19.51 GiB。入力が短いときの測定で、エージェントのツール定義や思考を含む初回待ち時間は上記の自走試験で測っている。[コールド・ウォーム比較](.runs/m4-cold-warm.jsonl)

同じ重みを使う参照実装と比較し、日本語の Swift 課題で最大確率のトークンを選ぶ連続生成が32個すべて一致した。別の入力では、全40層を通した出力スコアの相対 L2 誤差は0.00885で、首位と上位10候補の集合が一致した。[連続生成の照合](.runs/continuation/comparison.log)・[層ごとの照合](.runs/first-token/comparison.log)

Xcode でこのプロジェクトを開き、同梱アプリが実装・ビルドを繰り返す40分間を30秒おきに観測した。81回すべてでXcodeと同梱アプリが動作し、システムのメモリ圧迫レベルは1。熱状態は最初が nominal、その後は fair だった。スワップは開始時からすでに2,258.9 MiBあり、終了時は2,234.9 MiB。別に採取したスレッドサンプルでは、推論中もメインスレッドは AppKit のイベントループで待機していた。[40分の観測記録](.runs/m4-release-sustained.jsonl)・[推論中のスレッド](.runs/desktop-acceptance/release-sample.txt)

## 推論とツール

Swift で safetensors をメモリマップし、トークンごとに必要な n-gram 埋め込み行を読み出す。Metal のカーネルは混合ビット幅の行列積、再帰型の注意機構、KV キャッシュを使う注意機構、専門家選択、残差の混合を担当する。全層GPUでのアプリの初期設定では、同梱のMTP層または現在の会話の履歴から続きを提案し、本体40層が全語彙を評価して出力を確定する。

ツールはファイルの一覧、検索、範囲読み取り、作成・部分編集、ローカルコマンド、プロジェクトのビルドや構文検査、引数と標準入力を指定したプログラムやテストの実行を扱う。完了時には、変更したファイルが成功したビルドに含まれ、現在のファイルが検証時と一致し、実行結果を確認済みであることを調べる。仕様への適合は下記の外部試験で別に採点する。

`run_program` は標準入力を省略すると通常は0バイトで実行する。`line_ending` の `lf` と `crlf` は既存の改行を変換する。`final_lf` と `final_crlf` は最後の行も指定の改行で終える。エラー入力では期待する終了コードも指定できる。作業フォルダ内に検査用のシンボリックリンクも作れる。会話が長くなると元の依頼・追加指示・ファイル一覧・直近の操作・未解決の実行結果を読み直す。差分とビルド・実行の標準出力、標準エラーはウィンドウ内で開ける。

## 数値照合と自走試験

このMacで実装と相談の速度を測るには、リリースビルドを用意し、Xcodeを開いた状態で以下を順に実行する。各コマンドに別の未使用の出力先を指定する。最初の2本は依頼の種類ごとの試験、最後の1本は同じモデルで空の作業フォルダと新しい会話を交互に処理する試験。モデル読み込み後の最初の128トークンを過ぎてから、外部採点を除く作業時間が30分以上になるまで繰り返す。

```sh
swift build -c release --product qwen-agent
run="$(mktemp -d)"
python3 Scripts/evaluate-projects.py "$model" "$run/projects" --monitor-m4
python3 Scripts/evaluate-chat.py "$model" "$run/chat"
python3 Scripts/evaluate-resident.py "$model" "$run/resident" --seconds 1800
```

相談の `summary.json` には原文・応答・内容の検査結果と各ターンの速度が入る。内容の検査は時刻や金額などに限られ、文章全体の妥当性は保存した回答で確認する。連続試験の `summary.json` は個々の課題の結果に加えて、後半と最後の5分間の確定速度、GPUの読み書き、メモリ圧迫、スワップアウトを記録する。測定中は試験プロセスの通信を禁止し、Xcodeの終了、メモリ圧迫の警告、256 MiBを超えるスワップ使用量の増加、熱状態の serious 以上を検知したら試験を打ち切る。

開発用の参照環境には Python 3.11 と oMLX を使用する。製品の実行ファイルは Swift と Apple のフレームワークで動く。

```sh
uv venv --python 3.11 .reference-venv
uv pip install --python .reference-venv/bin/python -r Scripts/reference-requirements.txt
py=.reference-venv/bin/python
"$py" Scripts/check-tokenizer.py "$model"
"$py" Scripts/sample-projections.py "$model" .runs/projections
"$py" Scripts/compare-projections.py .runs/projections
"$py" Scripts/sample-block.py "$model" .runs/block0 0
"$py" Scripts/compare-block.py .runs/block0
"$py" Scripts/sample-block.py "$model" .runs/block3 3
"$py" Scripts/compare-block.py .runs/block3
"$py" Scripts/compare-block.py .runs/block0 4096
"$py" Scripts/compare-block.py .runs/block3 4096
"$py" Scripts/sample-block.py "$model" .runs/moe0 moe
"$py" Scripts/compare-experts.py .runs/moe0
"$py" Scripts/sample-block.py "$model" .runs/ngram ngram
"$py" Scripts/compare-ngram.py .runs/ngram
"$py" Scripts/compare-ple.py "$model"
mkdir -p .runs/trace
"$py" Scripts/reference-logits.py "$model" '[248045]' \
  --output .runs/trace/ref.logits.npy --layers .runs/trace/ref.layers.npy
.build/release/qwen-agent trace "$model" '[248045]' .runs/trace/native
"$py" Scripts/compare-trace.py .runs/trace/native .runs/trace/ref
"$py" Scripts/compare-continuation.py "$model" .runs/continuation
python3 Scripts/evaluate.py "$model" --task extensions --trials 1
```

`evaluate.py --task all --trials 5` は拡張子集計、CSV 集計、JSON タスク管理を各5回、毎回空の作業フォルダから実行する。macOS のサンドボックスでエージェントと子プロセスの通信を禁止する。モデルに見せていない入力で採点し、失敗を含む結果、最初のツールまでの時間、各操作の所要時間を `.runs/evaluation/` に記録する。各課題4回以上の合格で成功終了する。

過去の試行と同じ乱数を使って第5試行だけを行う場合は、`--seeds-from` に元の試行ディレクトリを指定し、`--first-trial 5 --trials 1` を追加する。新しい作業フォルダに結果が残り、元の記録と照合できる。

`evaluate.py --task repair --trials 1` は、コンパイルできない Swift ファイルを与える独立した復旧試験。実際のコンパイラエラーが最初の編集より前に記録され、修正後のビルド・実行と外部入力の検査が通ったときに合格する。

同梱アプリの評価には `--desktop ".build/Local Coding Agent.app"` を追加する。試行ごとにアプリのプロセスを起動し、作業フォルダと依頼を起動引数でウィンドウに渡す。通常の「実装を開始」と同じ処理が終わった後、試験用の `--quit-after-run` でウィンドウを閉じ、外部プロセスから成果物を検査する。

モデルの版とファイル別ダイジェストは `Scripts/model-manifest.json` に固定している。参照元は[モデル配布元](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/b2ba2a33a33b9885ec2795ad418bcf54735499d1)と[oMLX の該当リビジョン](https://github.com/jundot/omlx/tree/8afab1cf8927a5cfc965b9f1b5e5c0efc3bcbcb0)。

