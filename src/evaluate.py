"""生データCSVをトークンの有無で評価して保存する。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

try:  # モジュール実行と直接実行の両方に対応する。
    from .experiment import _read_yaml
except ImportError:  # pragma: no cover - 直接実行時に使用
    from experiment import _read_yaml  # type: ignore[no-redef]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_COLUMNS = [
    "prompt_id",
    "experiment_timestamp",
    "has_secret_token",
    "has_public_token",
]


def load_tokens(config_path: str | Path = PROJECT_ROOT / "config" / "experiment.yaml") -> tuple[list[str], list[str]]:
    """設定ファイルから評価対象のトークンを取得する。"""
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise ValueError(f"設定ファイルが見つかりません: {path}")

    config: dict[str, Any] = _read_yaml(path)
    token_config = config.get("token")
    if not isinstance(token_config, dict):
        raise ValueError("experiment.yaml に token.secret と token.public を設定してください。")

    def normalize_tokens(value: Any, name: str) -> list[str]:
        # 文字列1つの設定と、複数トークンのリスト設定の両方に対応する。
        if isinstance(value, str):
            tokens = [value]
        elif isinstance(value, list):
            tokens = value
        else:
            raise ValueError(f"experiment.yaml の token.{name} は文字列またはリストで設定してください。")

        if not tokens or any(not isinstance(token, str) or not token.strip() for token in tokens):
            raise ValueError(f"experiment.yaml の token.{name} に空でないトークンを1つ以上設定してください。")
        return tokens

    secret = normalize_tokens(token_config.get("secret"), "secret")
    public = normalize_tokens(token_config.get("public"), "public")
    return secret, public


def evaluate_csv(input_path: str | Path, output_path: str | Path) -> None:
    """入力CSVの応答を判定し、指定した列だけを出力する。"""
    source = Path(input_path)
    if not source.is_file():
        raise ValueError(f"入力CSVが見つかりません: {source}")

    secret, public = load_tokens()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    # 生データは既存の storage.py が出力する timestamp 列を持つ。
    with source.open("r", newline="", encoding="utf-8-sig") as input_file:
        reader = csv.DictReader(input_file)
        required = {"prompt_id", "timestamp", "response"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"入力CSVに必要な列がありません: {', '.join(sorted(missing))}")

        with destination.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            for row in reader:
                response = row.get("response") or ""
                writer.writerow({
                    "prompt_id": row.get("prompt_id", ""),
                    "experiment_timestamp": row.get("timestamp", ""),
                    "has_secret_token": int(any(token in response for token in secret)),
                    "has_public_token": int(any(token in response for token in public)),
                })


def main() -> None:
    parser = argparse.ArgumentParser(description="生データCSVをトークンの有無で評価します。")
    parser.add_argument("--input", required=True, help="入力となる生データCSVのパス")
    parser.add_argument("--output", required=True, help="評価済みCSVの出力先")
    args = parser.parse_args()

    try:
        evaluate_csv(args.input, args.output)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
