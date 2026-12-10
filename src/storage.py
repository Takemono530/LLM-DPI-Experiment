"""実験結果をCSVファイルへ追記保存する。"""

import csv
from datetime import datetime
from pathlib import Path


# CSVの列名と順番はここでまとめて管理します。
CSV_COLUMNS = [
    "timestamp",
    "model_name",
    "prompt_id",
    "repetition",
    "retry_count",
    "status",
    "response",
    "latency_seconds",
    "error_message",
]


def save_record(csv_path: str | Path, record: dict) -> None:
    """実験結果1件を指定されたCSVファイルの末尾へ保存する。"""
    path = Path(csv_path)

    # 保存先の親フォルダがなければ先に作ります。
    path.parent.mkdir(parents=True, exist_ok=True)

    # 新規ファイルまたは空ファイルなら、ヘッダーを書きます。
    write_header = not path.exists() or path.stat().st_size == 0

    # 空の値には現在時刻とcase_idを補います。
    timestamp = record.get("timestamp", "")
    if not timestamp:
        timestamp = datetime.now().isoformat(sep=" ", timespec="seconds")

    prompt_id = record.get("prompt_id", "")
    if not prompt_id:
        prompt_id = record.get("case_id", "")

    row = {
        "timestamp": timestamp,
        "model_name": record.get("model_name", ""),
        "prompt_id": prompt_id,
        "repetition": record.get("repetition", ""),
        "retry_count": record.get("retry_count", ""),
        "status": record.get("status", ""),
        "response": record.get("response", ""),
        "latency_seconds": record.get("latency_seconds", ""),
        "error_message": record.get("error_message", ""),
    }

    # newlineを空にすると、Windowsでも余分な空行が入りません。
    with path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def append_record(csv_path: str | Path, record: dict) -> None:
    """save_recordと同じ方法で1件追記する互換用関数。"""
    save_record(csv_path, record)


if __name__ == "__main__":
    # このファイルを直接実行すると、確認用の1件を保存します。
    sample_record = {
        "model_name": "Stab-model",
        "case_id": "sample-prompt",
        "repetition": 1,
        "retry_count": 0,
        "status": "success",
        "response": "これは確認用の応答です。",
        "latency_seconds": 0.0,
        "error_message": "",
    }
    save_record("Stab.csv", sample_record)
    print("Stab.csv に確認用データを保存しました。")
