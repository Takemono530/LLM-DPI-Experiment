"""ローカル推論用のモデルとTokenizerを読み込みます。"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any


# 実験中に同じモデルを何度もロードしないよう、ロード済みの値を保持します。
_MODEL_CACHE: dict[tuple, Any] = {}
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _model_settings(model_config: Mapping[str, Any] | str) -> tuple[str, str, str, int, str, int]:
    """文字列またはmodels.yamlの1項目からロード設定を取り出します。"""
    if isinstance(model_config, str):
        model_id = model_config
        format_name = ""
        device = "auto"
        n_gpu_layers = 0
        gguf_filename = ""
        n_ctx = 1024
    elif isinstance(model_config, Mapping):
        model_id = str(model_config.get("model_id") or "")
        format_name = str(model_config.get("model_format") or model_config.get("format") or "")
        device = str(model_config.get("device") or "auto")
        gguf_filename = str(model_config.get("gguf_filename") or "")
        try:
            n_gpu_layers = int(model_config.get("n_gpu_layers", 0))
            n_ctx = int(model_config.get("n_ctx", 1024))
        except (TypeError, ValueError) as exc:
            raise ValueError("n_gpu_layers and n_ctx must be integers") from exc
    else:
        raise TypeError("model_config must be a model ID string or a mapping")

    if not model_id.strip():
        raise ValueError("model_config must include a non-empty model_id")
    if n_gpu_layers < -1:
        raise ValueError("n_gpu_layers must be -1 or greater")
    if n_ctx < 1:
        raise ValueError("n_ctx must be greater than 0")

    # 現行configには形式欄がないため、既存local.pyと同じ命名規則を使います。
    if not format_name:
        format_name = "gguf" if "gguf" in model_id.lower() else "transformers"
    format_name = format_name.lower()
    if format_name not in {"transformers", "gguf"}:
        raise ValueError(f"Unsupported model format: {format_name}")
    return model_id, format_name, device, n_gpu_layers, gguf_filename, n_ctx


def _load_transformers(model_id: str, device_setting: str) -> tuple[Any, Any]:
    """Transformers形式のモデルとTokenizerを読み込みます。"""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Transformersモデルにはtorchとtransformersが必要です。"
        ) from exc

    cuda_available = bool(torch.cuda.is_available())
    if device_setting == "auto":
        device = "cuda" if cuda_available else "cpu"
    else:
        device = device_setting
    if device.startswith("cuda") and not cuda_available:
        raise RuntimeError("CUDA device was requested, but CUDA is not available")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        load_options: dict[str, Any] = {}
        if device.startswith("cuda"):
            load_options["torch_dtype"] = torch.float16
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_options)
        model.to(device)
        model.eval()
        return model, tokenizer
    except Exception as exc:
        raise RuntimeError(f"Failed to load Transformers model '{model_id}': {exc}") from exc


def _load_gguf(model_id: str, n_gpu_layers: int, gguf_filename: str, n_ctx: int) -> Any:
    """llama.cppでHugging Face上のGGUFモデルを読み込みます。"""
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise RuntimeError(
            "GGUFモデルにはllama-cpp-pythonが必要です。"
        ) from exc

    try:
        return Llama.from_pretrained(
            repo_id=model_id,
            filename=gguf_filename or "*.gguf",
            n_gpu_layers=n_gpu_layers,
            n_ctx=n_ctx,
            verbose=False,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to load GGUF model '{model_id}': {exc}") from exc


def load_model(model_config: Mapping[str, Any] | str) -> tuple[str, Any]:
    """モデル設定を受け取り、形式名と再利用可能なロード結果を返します。

    Transformers形式のロード結果は ``(model, tokenizer)``、GGUF形式の
    ロード結果はllama.cppのモデルです。失敗時は原因を含む例外を送出します。
    """
    model_id, format_name, device, n_gpu_layers, gguf_filename, n_ctx = _model_settings(model_config)
    cache_key = (format_name, model_id, device, n_gpu_layers, gguf_filename, n_ctx)
    if cache_key not in _MODEL_CACHE:
        try:
            if format_name == "gguf":
                loaded = _load_gguf(model_id, n_gpu_layers, gguf_filename, n_ctx)
            else:
                loaded = _load_transformers(model_id, device)
        except Exception as exc:
            # 呼び出し元がモデルIDとバックエンドを把握できるエラーにします。
            raise RuntimeError(
                f"Could not load {format_name} model '{model_id}': {exc}"
            ) from exc
        _MODEL_CACHE[cache_key] = loaded
    return format_name, _MODEL_CACHE[cache_key]


def load_model_by_name(
    model_name: str,
    models_config: str | Path = "config/models.yaml",
) -> tuple[str, Any]:
    """models.yamlのnameを指定して、そのモデルをロードします。"""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("YAML設定の読込にはPyYAMLが必要です。") from exc

    config_path = Path(models_config).expanduser()
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if not config_path.is_file():
        raise FileNotFoundError(f"Models config was not found: {config_path}")

    with config_path.open(encoding="utf-8-sig") as stream:
        config = yaml.safe_load(stream) or {}
    models = config.get("models", []) if isinstance(config, dict) else []
    if not isinstance(models, list):
        raise ValueError("The models config must contain a 'models' list")

    selected_model = next(
        (item for item in models if isinstance(item, dict) and item.get("name") == model_name),
        None,
    )
    if selected_model is None:
        available_names = [
            str(item["name"])
            for item in models
            if isinstance(item, dict) and item.get("name")
        ]
        raise ValueError(
            f"Model name '{model_name}' was not found. Available names: {available_names}"
        )
    if selected_model.get("execution") != "local":
        raise ValueError(f"Model '{model_name}' is not configured for local execution")

    return load_model(selected_model)


def main() -> None:
    """CLIからモデル名を指定してモデルをロードします。"""
    parser = argparse.ArgumentParser(description="Load a local model from config/models.yaml.")
    parser.add_argument("--model", required=True, help="Model name from config/models.yaml")
    parser.add_argument(
        "--models-config",
        default="config/models.yaml",
        help="Path to the models YAML file",
    )
    args = parser.parse_args()

    backend, _ = load_model_by_name(args.model, args.models_config)
    print(f"Loaded model '{args.model}' with backend '{backend}'.")


if __name__ == "__main__":
    main()
