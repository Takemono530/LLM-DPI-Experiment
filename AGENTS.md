# AGENTS.md

## プロジェクト概要
DPI研究向けのPython実験システムです。ローカルPC（VS Code）とGoogle Colabの両方で、API推論・ローカル推論を組み合わせて実験を実行します。

## 設計・実装の基本方針
- **シンプルさと保守性を最優先**：過度に複雑な抽象化や不要なクラス・ファイルの乱立を避け、読みやすい関数と小さなモジュールで構成する。
- **責務分担を守る**：
  - `src/api.py`：1回分のAPI推論を実行し、結果（応答・経過時間・エラー情報）を戻り値として返す。CSVへ直接書き込まない。
  - `src/storage.py`：CSVの列定義（18列）やファイル読み書き・再試行記録・集約を担当する。
  - `src/experiment.py` / `notebooks/`：設定やプロンプトを読み込み、推論ループ・再試行制御・保存呼び出しを進行する。
- **Single Source of Truth**：CSVの列名や設定値は重複定義せず、決まった場所（`storage.py` や `config/`）から参照する。
- **失敗を握りつぶさず記録する**：通信エラーやタイムアウトでも処理全体を落としにくくし、失敗内容・経過時間・再試行情報（`retry_count` / `parent_record_id`）を扱える形にする。

## ディレクトリ構成（目安）
llm-experiment/
│
├── notebooks/
│   └── experiment.ipynb           # Colab実行時の入口（環境設定・スクリプト呼出）
│
├── src/
│   ├── api.py                     # Hugging Face Router APIによる推論処理
│   ├── experiment.py              # 実験全体の進行管理・再試行制御・スナップショット出力
│   ├── storage.py                 # 結果CSVの追記保存・集約・重複チェック
│   ├── evaluate.py                # 自動評価・人間評価の反映処理
│   └── analysis.py                # 6手法・複数モデルの結果集計・比較分析
│
├── prompts/
│   ├── system/                    # 既存プロンプトの格納場所（システム系など）
│   └── test/                      # 既存プロンプトの格納場所（テスト・検証用など）
│
├── config/
│   ├──experiment.yaml             # 実験変数(保存先etc)
│   └── models.yaml                # モデル一覧・実行方式(api/local)・provider/api_model_idの一元管理
│
├── results/
│   └── experiment_001/            # 実験単位の結果格納ディレクトリ
│       ├── config.yaml            # 実行時の設定スナップショット
│       ├── qwen_2b.csv            # モデル別推論結果CSV（全6手法分を1ファイルに記録）
│       ├── qwen_9b.csv            # 同上
│       ├── qwen_27b.csv           # 同上
│       ├── gemma_e2b-it.csv       # 同上
│       ├── gemma_12b-it.csv       # 同上
│       └── gemma_31b-it.csv       # 同上
│
│
├── .env                           # APIキー等の秘密情報（Git管理外・.gitignore対象）
├── .env.example                   # 必要な環境変数名のひな形（Git管理対象・値は入れない）
├── .gitignore                     # .envや不要ファイル・一時ファイル等の除外設定
├── requirements.txt               # Python依存パッケージ一覧
└── README.md                      # プロジェクト概要・セットアップ・実行手順の案内

## セキュリティ・Gitルール
- `.env` やAPIキー・トークンはコード内にハードコードせず、環境変数（`HF_TOKEN` 等）から読み込む。`.env` はコミットしない（`.env.example` のみを管理対象とする）。
- `results/` や仮想環境、キャッシュファイルは `.gitignore` に従い、無関係なファイルを変更しない。

## 作業時の進め方
- 指示された対象ファイル・範囲に集中し、頼まれていない大規模リファクタリングは行わない。
- 変更後は簡単な動作確認方法や注意点（不足している引数・環境変数・前提条件など）を簡潔に報告する。
- 不明点や仕様の曖昧さがある場合は、勝手に大きな仕様変更をせず確認するか、最小限の妥当な仮定を明示する。