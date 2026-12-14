<p align="center">
  <img src="Assets/Brand/airin-logo.png" alt="Airin — A fast, responsive AI agent optimized for MacBook Air." width="626">
</p>

<h3 align="center">MacBook Air に最適化した応答の速い AI エージェントです。</h3>

## 名前とアイコンの由来

<img src="Assets/Brand/airin-icon.png" alt="青い南部鉄器の風鈴に淡い黄色の短冊をつけた Airin のアイコン" align="right" width="124">

MacBook Air の「Air」と、AI の計算に使う Apple の「Metal」から、風を受けて鳴る南部鉄器の風鈴を思い浮かべました。

**Air + Rin**

MacBook Air の「Air」から風を、AI の計算に使う Apple の「Metal」から金属を連想しました。そこから思い浮かんだのが風を受けて鳴る南部鉄器の風鈴です。Airin の「rin」はこの「鈴」の読みから取りました。

**AI + Rin**

Airin を r の前で区切ると「AI」と「rin」になります。コードの修正を頼むときも明日の予定を相談するときも、相手は普段使っている Mac で動く AI です。その身近さを表す「隣人」の「隣」も風鈴の「鈴」と同じく「りん」と読みます。

**Air + In**

Airin では質問の解釈から回答の生成までを手元の Mac で行います。「自分の Mac の中にある AI」を英語で表すと「AI in your Mac」です。MacBook Air の「Air」に続く「in」はこの「中に」を表しています。

## 概要

[English](README.md)

Airin は Apple シリコン搭載の Mac で動く AI アシスタントです。フォルダを開いてコードの調査や修正、テストを頼めます。メールの下書きやメモの整理には、フォルダを開かずに使えるチャットが便利です。

Swift と Metal で [Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp) を動かします。セットアップ後はオフラインで使えます。必要に応じて Web 検索や外部サービスとの連携も利用できます。

## はじめに

対応 OS は **macOS 27** です。ユニファイドメモリ 32 GB の M4 MacBook Air で動作を確認しています。初回起動時に手元のモデルを選ぶか、アプリからモデル（**35.2 GB**）をダウンロードしてください。

- [インストールとモデルの準備](docs/ja/setup.md)
- [プロジェクトとチャットの使い方](docs/ja/guide.md)
- [モデルの設定、操作の権限、スキル](docs/ja/settings.md)
- [Web 検索とコネクター](docs/ja/connections.md)
- [困ったときは](docs/ja/troubleshooting.md)
- [コマンドラインでの使い方と開発](docs/ja/development.md)
- [M4 MacBook Air でのベンチマーク](docs/ja/benchmarks.md)

[MIT ライセンス](LICENSE) · モデルと外部ライブラリにはそれぞれのライセンスが適用されます。
