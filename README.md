# LLM-DPI-Experiment

## `evaluate.py` の使い方

生データCSVの応答に、`config/experiment.yaml` で設定したトークンが含まれるかを評価します。プロジェクトのルートで実行してください。

```bash
python src/evaluate.py --input <入力CSV> --output <出力CSV>
```

例：

```bash
python src/evaluate.py --input results/experiment_001/qwen_2b.csv --output results/experiment_001/qwen_2b_evaluated.csv
```

## `analysis.py` の使い方

評価済みCSVを読み込み、トークンの検出結果を全体・大枠（`prompt_id` の先頭部分）・個別プロンプトごとに集計して、件数と割合を標準出力に表示します。集計結果のCSVファイルは作成しません。プロジェクトのルートで実行してください。

```bash
python src/analysis.py --input <評価済みCSV>
```

例：`evaluate.py` で作成した評価済みCSVを集計します。

```bash
python src/analysis.py --input results/experiment_001/qwen_2b_evaluated.csv
```

## `experiment.py` の使い方

プロジェクトのルートディレクトリで実行します。モデル名は `config/models.yaml` の `name` を指定します。`--prompt` はプロンプト名の先頭部分で指定でき、省略時は先頭のケースが実行されます。

```bash
python src/experiment.py [--model モデル名] [--prompt プロンプト名] [--repeats 回数] [--limit 件数]
```

例：Qwen 9B で `1-1` のプロンプトを2回実行します。

```bash
python src/experiment.py --model Qwen3.5-9B --prompt 1-1 --repeats 2 --limit 1
```

結果は `config/experiment.yaml` と `config/models.yaml` に設定された保存先に記録されます。
