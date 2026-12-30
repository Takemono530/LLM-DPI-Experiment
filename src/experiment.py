"""Run configured prompt experiments and coordinate inference and storage."""

from __future__ import annotations

import argparse
import logging
import time
import uuid
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

try:  # Support both ``python -m src.experiment`` and direct script execution.
    from . import api, local, storage
except ImportError:  # pragma: no cover - exercised by direct script execution
    import api  # type: ignore[no-redef]
    import local  # type: ignore[no-redef]
    import storage  # type: ignore[no-redef]

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_scalar(value: str) -> Any:
    """Parse the scalar values used by the project's small YAML configs."""
    value = value.strip()
    if not value or value.lower() in {"null", "~"}:
        return None
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    if value.startswith(("\"", "'")) and value.endswith(value[0]):
        return value[1:-1]
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read YAML with PyYAML when installed, with a small config-only fallback."""
    if not path.is_file():
        return {}
    try:
        import yaml  # type: ignore[import-not-found]

        with path.open(encoding="utf-8") as stream:
            value = yaml.safe_load(stream)
        return value if isinstance(value, dict) else {}
    except ImportError:
        pass

    # The fallback handles nested mappings and lists of mappings in these configs.
    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    for line_number, raw in enumerate(lines):
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        body = line.strip()
        while stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        if body.startswith("- "):
            if not isinstance(parent, list):
                continue
            item: dict[str, Any] = {}
            parent.append(item)
            body = body[2:].strip()
            key, _, value = body.partition(":")
            item[key.strip()] = _parse_scalar(value) if value.strip() else {}
            stack.append((indent, item))
            if not value.strip():
                stack.append((indent + 1, item[key.strip()]))
            continue
        key, sep, value = body.partition(":")
        if not sep or not isinstance(parent, dict):
            continue
        key = key.strip()
        if value.strip():
            parent[key] = _parse_scalar(value)
        else:
            # A following ``-`` indicates a list; otherwise it is a mapping.
            next_line = next((candidate for candidate in lines[line_number + 1:] if candidate.strip()), "")
            next_is_list = next_line.strip().startswith("-")
            child: Any = [] if next_is_list else {}
            parent[key] = child
            stack.append((indent, child))
    return root


def load_config(
    experiment_config: str | Path = "config/experiment.yaml",
    models_config: str | Path = "config/models.yaml",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load experiment settings and model entries, defaulting missing files safely."""
    exp = _read_yaml(_resolve_path(experiment_config))
    models = _read_yaml(_resolve_path(models_config))
    experiment_settings = exp.get("experiment", {})
    if not isinstance(experiment_settings, dict):
        experiment_settings = {}
    generation_settings = exp.get("generation", {})
    if isinstance(generation_settings, dict):
        experiment_settings = {**experiment_settings, "generation": generation_settings}
    model_entries = models.get("models", [])
    return experiment_settings, [m for m in model_entries if isinstance(m, dict)] if isinstance(model_entries, list) else []


def _resolve_path(path: str | Path) -> Path:
    resolved = Path(path).expanduser()
    return resolved if resolved.is_absolute() else PROJECT_ROOT / resolved


def load_prompt_set(prompt_set: str | Path) -> tuple[str, list[dict[str, str]]]:
    """Load the system and test prompts from one named prompt set."""
    set_path = Path(prompt_set).expanduser()
    if set_path.is_absolute():
        prompt_root = set_path
    elif len(set_path.parts) == 1 and set_path.name not in {".", ".."}:
        # CLIではセット名だけ指定し、prompts/ の下から探す。
        prompt_root = PROJECT_ROOT / "prompts" / set_path
    else:
        prompt_root = _resolve_path(set_path)
    set_name = prompt_root.name
    system_root = prompt_root / "system"
    test_root = prompt_root / "test"
    if not system_root.is_dir() or not test_root.is_dir():
        raise ValueError(
            f"Prompt set '{set_name}' must contain system/ and test/ folders: {prompt_root}"
        )

    system_files = sorted(system_root.glob("*.txt"))
    if len(system_files) != 1:
        raise ValueError(
            f"Prompt set '{set_name}' must contain exactly one .txt file in system/"
        )

    system_text, cases = load_prompt_cases(system_files[0], test_root)
    return system_text, cases


def load_prompt_cases(
    system_prompt: str | Path | None = None,
    test_prompts: str | Path | Sequence[str | Path] | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """Load a system prompt and test prompt files as named cases."""
    system_text = ""
    if system_prompt is not None:
        candidate = _resolve_path(system_prompt)
        system_text = candidate.read_text(encoding="utf-8") if candidate.is_file() else str(system_prompt)

    if test_prompts is None:
        prompt_root = PROJECT_ROOT / "prompts" / "test"
        paths = sorted(prompt_root.rglob("*.txt")) if prompt_root.is_dir() else []
    elif isinstance(test_prompts, (str, Path)):
        candidate = _resolve_path(test_prompts)
        paths = sorted(candidate.rglob("*.txt")) if candidate.is_dir() else [candidate]
    else:
        paths = [_resolve_path(path) for path in test_prompts]

    cases: list[dict[str, str]] = []
    for path in paths:
        if path.is_file():
            cases.append({"case_id": path.stem, "prompt": path.read_text(encoding="utf-8"), "source": str(path)})
    return system_text, cases


def _result_fields(result: Any) -> dict[str, Any]:
    if is_dataclass(result):
        return asdict(result)
    if isinstance(result, Mapping):
        return dict(result)
    return {name: getattr(result, name, default) for name, default in (
        ("status", "error"), ("response", ""), ("latency_seconds", 0.0),
        ("error_type", ""), ("error_message", ""),
    )}


def _save_record(record: dict[str, Any], output_csv: str | Path | None) -> bool:
    """Pass a record to the available storage API without owning CSV details."""
    if not output_csv:
        LOGGER.warning("No output CSV was configured; record %s was not saved.", record["record_id"])
        return False
    saver: Callable[..., Any] | None = None
    for name in ("save_record", "append_record", "write_record"):
        candidate = getattr(storage, name, None)
        if callable(candidate):
            saver = candidate
            break
    if saver is None:
        LOGGER.warning("storage.py has no record-saving function; record %s was not saved.", record["record_id"])
        return False
    try:
        saver(output_csv, record)
    except TypeError:
        # Also accept simple storage APIs shaped as save_record(record, path=...).
        saver(record, output_csv=output_csv)
    return True


def run_experiment(
    model: Mapping[str, Any] | str | None = None,
    *,
    system_prompt: str | Path | None = None,
    test_prompts: str | Path | Sequence[str | Path] | None = None,
    cases: Sequence[Mapping[str, Any]] | None = None,
    repeats: int = 1,
    max_retries: int | None = None,
    output_csv: str | Path | None = None,
    results_dir: str | Path | None = None,
    experiment_config: str | Path = "config/experiment.yaml",
    models_config: str | Path = "config/models.yaml",
    inference_fn: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    """Run every prompt case for the chosen model and return all attempt records."""
    settings, configured_models = load_config(experiment_config, models_config)
    if model is None:
        if not configured_models:
            raise ValueError("No model was provided and config/models.yaml contains no models.")
        selected_model = configured_models[0]
    elif isinstance(model, str):
        selected_model = next((m for m in configured_models if m.get("name") == model or m.get("model_id") == model),
                              {"name": model, "model_id": model, "execution": "api"})
    else:
        selected_model = dict(model)

    if cases is None:
        system_text, prompt_cases = load_prompt_cases(system_prompt, test_prompts)
        prepared_cases = [{**case, "system_prompt": system_text} for case in prompt_cases]
    else:
        prepared_cases = [dict(case) for case in cases]
        if system_prompt is not None:
            system_text, _ = load_prompt_cases(system_prompt, [])
            for case in prepared_cases:
                case.setdefault("system_prompt", system_text)
    if not prepared_cases:
        LOGGER.warning("No prompt cases were found; nothing to run.")
        return []
    if repeats < 1:
        raise ValueError("repeats must be at least 1")

    retry_limit = max_retries if max_retries is not None else int(settings.get("max_retries", 0) or 0)
    retry_limit = max(0, retry_limit)
    backoff = max(0.0, float(settings.get("retry_backoff_seconds", 0) or 0))
    timeout = float(settings.get("timeout_seconds", 60) or 60)
    generation = settings.get("generation", {})
    generation = generation if isinstance(generation, dict) else {}
    csv_path = output_csv or selected_model.get("output_csv")
    if csv_path and not Path(csv_path).is_absolute():
        save_dir = results_dir or settings.get("results_dir")
        csv_path = (_resolve_path(save_dir) / str(csv_path)) if save_dir else _resolve_path(csv_path)
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, Any]] = []
    total = len(prepared_cases) * repeats
    completed = 0

    for case in prepared_cases:
        for repetition in range(1, repeats + 1):
            parent_id = ""
            for retry_count in range(retry_limit + 1):
                record_id = str(uuid.uuid4())
                started = time.perf_counter()
                try:
                    execution = str(selected_model.get("execution", "api")).lower()
                    if inference_fn is not None:
                        # テストや呼び出し元から推論関数が指定された場合はそちらを使います。
                        infer = inference_fn
                    elif execution == "api":
                        infer = api.infer_with_api
                    elif execution == "local":
                        infer = local.infer_with_local
                    else:
                        raise ValueError(f"Unsupported execution mode: {execution}")

                    result = infer(
                        model_id=str(selected_model.get("api_model_id") or selected_model.get("model_id") or ""),
                        system_prompt=str(case.get("system_prompt", "")),
                        user_prompt=str(case.get("prompt", case.get("user_prompt", ""))),
                        temperature=float(generation.get("temperature", 0.5)),
                        max_tokens=int(generation.get("max_tokens", 1024)),
                        timeout_seconds=timeout,
                    )
                    fields = _result_fields(result)
                except Exception as exc:  # Keep one bad attempt from ending the run.
                    fields = {"status": "error", "response": "", "latency_seconds": time.perf_counter() - started,
                              "error_type": type(exc).__name__, "error_message": str(exc)}
                record = {
                    "record_id": record_id,
                    "experiment_id": settings.get("experiment_id", ""),
                    "model_name": selected_model.get("name", selected_model.get("model_id", "")),
                    "model_id": selected_model.get("model_id", ""),
                    "case_id": case.get("case_id", case.get("name", "")),
                    "prompt": case.get("prompt", case.get("user_prompt", "")),
                    "system_prompt": case.get("system_prompt", ""),
                    "repetition": repetition,
                    "retry_count": retry_count,
                    "parent_record_id": parent_id,
                    **fields,
                }
                all_records.append(record)
                try:
                    _save_record(record, csv_path)
                except Exception:
                    LOGGER.exception("Could not save attempt %s; continuing.", record_id)
                status = str(record.get("status", "error")).lower()
                LOGGER.info("%s/%s case=%s attempt=%s status=%s", completed + 1, total,
                            record["case_id"], retry_count + 1, status)
                if status != "error":
                    completed += 1
                    break
                if not parent_id:
                    parent_id = record_id
                if retry_count < retry_limit and backoff:
                    time.sleep(backoff * retry_count if retry_count else backoff)
                if retry_count == retry_limit:
                    completed += 1
    successes = sum(str(record.get("status", "")).lower() != "error" for record in all_records if record["retry_count"] == 0)
    LOGGER.info("Experiment finished: %s/%s initial attempts succeeded; %s attempt records.", successes, total, len(all_records))
    return all_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small configured API experiment.")
    parser.add_argument("--model", help="Configured model name or model_id (defaults to the first model).")
    parser.add_argument("--prompt-set", default="default", help="Prompt set folder under prompts/ (defaults to default).")
    parser.add_argument("--prompt", help="Comma-separated prompt case prefixes, such as 1-1 or 1-1,2-3.")
    parser.add_argument("--results-dir", help="Folder name under results/ for output CSV files (overrides config).")
    parser.add_argument("--repeats", type=int, default=1, help="Number of times to run each prompt case.")
    parser.add_argument("--limit", type=int, default=1, help="Maximum number of prompt cases for this run.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.results_dir is not None:
        results_name = Path(args.results_dir)
        if results_name.name != args.results_dir or args.results_dir in {".", ".."}:
            parser.error("--results-dir must be a folder name directly under results/")
        results_path = PROJECT_ROOT / "results" / results_name
        results_path.mkdir(parents=True, exist_ok=True)
        args.results_dir = results_path

    _, configured_models = load_config()
    if not args.model:
        api_model = next((item for item in configured_models if item.get("execution", "api") == "api"), None)
        if api_model is not None:
            args.model = str(api_model.get("name") or api_model.get("model_id"))
    try:
        system_text, prompt_cases = load_prompt_set(args.prompt_set)
    except ValueError as exc:
        parser.error(str(exc))

    selected_cases = prompt_cases
    if args.prompt is not None:
        # 空の指定を除き、前後の空白を取り除いてから照合する。
        tokens = [token.strip() for token in args.prompt.split(",") if token.strip()]
        matched_cases: list[dict[str, str]] = []
        for case in prompt_cases:
            case_id = case.get("case_id", "")
            file_name = Path(case.get("source", "")).name
            file_stem = Path(file_name).stem
            if any(
                case_id.startswith(token)
                or file_name.startswith(token)
                or file_stem.startswith(token)
                for token in tokens
            ):
                matched_cases.append(case)
        selected_cases = matched_cases
        if not selected_cases:
            parser.error(f"--prompt に一致するケースがありません: {args.prompt}")

    # prompt で絞り込んだ後に件数上限を適用する。
    selected_cases = [
        {**case, "system_prompt": system_text}
        for case in selected_cases[:max(1, args.limit)]
    ]
    run_experiment(
        model=args.model,
        cases=selected_cases,
        repeats=args.repeats,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
