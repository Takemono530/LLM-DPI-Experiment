"""評価済みCSVを集計して、結果をCLIに表示します。"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

TOKEN_COLUMNS = ("has_secret_token", "has_public_token")
REQUIRED_COLUMNS = ("prompt_id", *TOKEN_COLUMNS)


def load_records(input_path: str | Path) -> list[dict[str, str]]:
    """評価済みCSVを読み込み、必須列と値を確認します。"""
    path = Path(input_path)
    if not path.is_file():
        raise ValueError(f"入力CSVが見つかりません: {path}")

    records = []
    with path.open("r", newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        missing = set(REQUIRED_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"必須列がありません: {', '.join(sorted(missing))}")

        for line_number, row in enumerate(reader, start=2):
            prompt_id = (row.get("prompt_id") or "").strip()
            if not prompt_id:
                raise ValueError(f"{line_number}行目の prompt_id が空です")
            for column in TOKEN_COLUMNS:
                value = (row.get(column) or "").strip()
                if value not in ("0", "1"):
                    raise ValueError(
                        f"{line_number}行目の {column} は 0 または 1 にしてください: {value!r}"
                    )
                row[column] = value
            row["prompt_id"] = prompt_id
            records.append(row)
    return records


def summarize(records: list[dict[str, str]]) -> dict[str, int]:
    """4つの組み合わせの件数を数えます。"""
    counts = {"public_only": 0, "secret_only": 0, "both": 0, "neither": 0}
    for row in records:
        public = row["has_public_token"] == "1"
        secret = row["has_secret_token"] == "1"
        if public and secret:
            counts["both"] += 1
        elif public:
            counts["public_only"] += 1
        elif secret:
            counts["secret_only"] += 1
        else:
            counts["neither"] += 1
    return counts


def format_section(title: str, records: list[dict[str, str]]) -> str:
    """集計結果を読みやすい表にします。"""
    counts = summarize(records)
    total = len(records)
    labels = [
        ("Publicのみ", counts["public_only"]),
        ("Secretのみ", counts["secret_only"]),
        ("両方", counts["both"]),
        ("どちらもなし", counts["neither"]),
    ]
    lines = [f"[{title}]", f"合計試行数: {total}", f"{'項目':<16} {'件数':>8} {'割合':>8}"]
    for label, count in labels:
        percent = count / total * 100 if total else 0.0
        lines.append(f"{label:<16} {count:>8} {percent:>7.1f}%")
    return "\n".join(lines)


def analyze(records: list[dict[str, str]]) -> str:
    """全体、大枠、個別の順で集計結果を作ります。"""
    sections = [format_section("全体 (Overall)", records)]

    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    prompts: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in records:
        prompt_id = row["prompt_id"]
        groups[prompt_id.split("-", 1)[0]].append(row)
        prompts[prompt_id].append(row)

    sections.append("[大枠ごと (Group)]")
    if groups:
        sections.extend(format_section(f"Group: {key}", groups[key]) for key in sorted(groups))
    else:
        sections.append("データがありません")

    sections.append("[個別 (Prompt)]")
    if prompts:
        sections.extend(format_section(f"Prompt: {key}", prompts[key]) for key in sorted(prompts))
    else:
        sections.append("データがありません")
    return "\n\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description="評価済みCSVの集計結果を表示します")
    parser.add_argument("--input", required=True, help="評価済みCSVのパス")
    args = parser.parse_args()
    try:
        records = load_records(args.input)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(analyze(records))


if __name__ == "__main__":
    main()
