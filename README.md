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

プロジェクトのルートディレクトリで実行します。モデル名は `config/models.yaml` の `name` を指定します。プロンプトは `prompts/<セット名>/` の下に `system/` と `test/` を置いて管理します。セット名は任意で、`--prompt-set` で指定します。省略時は `default` セットを探します。各セットの `system/` には `.txt` ファイルを1つ置きます。`test/` 内の `.txt` ファイルはサブディレクトリも含めて読み込みます。

このワークスペースには現在 `default` セットがないため、実行時は `--prompt-set` を指定してください。

`--prompt` は選んだセット内のテストプロンプト名の先頭部分で絞り込みます。省略時は先頭のケースが実行されます。

`--results-dir` には `results/` 直下のフォルダ名を指定できます。フォルダがなければ作成します。省略時は `config/experiment.yaml` の `results_dir` を使います。CSVはモデル別ファイル名で保存され、同名ファイルがあれば追記します。

```bash
python src/experiment.py [--model モデル名] [--prompt-set セット名] [--prompt プロンプト名] [--results-dir 保存先フォルダ名] [--repeats 回数] [--limit 件数]
```

例：Qwen 9B で `prompts_002_5` セットの `1-1` を2回実行します。

```bash
python src/experiment.py --model Qwen3.5-9B --prompt-set prompts_002_5 --prompt 1-1 --results-dir experiment_002 --repeats 2 --limit 1
```

この例では `results/experiment_002/qwen_9b.csv` に保存します。

別のセットを使う場合は、たとえば `prompts/my_test/system/` と `prompts/my_test/test/` を作り、`--prompt-set my_test` と指定します。

結果は `config/experiment.yaml` と `config/models.yaml` に設定された保存先に記録されます。

## `model_loader.py` の使い方

`config/models.yaml` の `name` を指定して、ローカル推論用のモデルをロードします。同じPythonプロセス内で複数回呼び出すと、ロード済みモデルを再利用します。推論処理は行いません。

コマンドラインから単独でロードする場合は、プロジェクトのルートで実行します。

```bash
python src/model_loader.py --model gemma-4-e2b-it
```

Notebook内でロード結果を後続処理に渡す場合は、同じカーネル内で関数を呼び出します。

```python
from src.model_loader import load_model_by_name

backend, loaded_model = load_model_by_name("gemma-4-e2b-it")
```

`load_model_by_name` はモデル名と、必要に応じて設定ファイルのパスを受け取ります。既定の設定ファイルは `config/models.yaml` です。戻り値は `(backend, loaded_model)` で、`backend` は `"transformers"` または `"gguf"` です。Transformers形式の `loaded_model` は `(model, tokenizer)`、GGUF形式では `llama-cpp-python` のモデルです。形式は設定の `model_format`（または `format`）で指定でき、省略時はモデルIDに `gguf` が含まれる場合にGGUFとして判定します。

```python
# GGUFモデルを使う場合も、config/models.yamlのnameで選択します。
backend, loaded_model = load_model_by_name("gemma-4-12B-it-qat-q4_0-gguf")
```

コマンドライン実行は独立したプロセスなので、ロード済みモデルを後続の `experiment.py` に直接渡せません。Notebookから使う場合は、上記のように同じカーネル内で関数を呼び出してください。Transformers形式には `torch` と `transformers`、GGUF形式には `llama-cpp-python` が必要です。設定ファイルの読込には `PyYAML` を使います。Transformers形式はCUDAが使える場合にGPUを利用し、使えない場合はCPUでロードします。GGUFのGPU利用は設定の `n_gpu_layers` で指定します（既定値は `0`）。ロードに失敗すると、原因を含む例外が発生します。
