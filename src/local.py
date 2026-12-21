"""TransformersまたはGGUFモデルでローカル推論を行います。"""

from dataclasses import dataclass
import time
from typing import Any

try:  # パッケージ実行と直接実行の両方に対応します。
    from .model_loader import load_model
except ImportError:  # python src/local.py の場合
    from model_loader import load_model


@dataclass
class LocalResult:
    """ローカル推論の結果としてexperiment.pyへ返す値。"""

    status: str
    response: str
    latency_seconds: float
    error_type: str
    error_message: str


def _generate_with_transformers(
    model: Any,
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    """チャット形式の入力からTransformersで応答を生成します。"""
    import torch

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    # モデルごとのチャット形式に合わせて入力を作ります。
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    inputs = {key: value.to(model.device) for key, value in inputs.items()}

    generation_options: dict[str, Any] = {
        "max_new_tokens": max_tokens,
        "do_sample": temperature > 0,
    }
    if temperature > 0:
        generation_options["temperature"] = temperature

    with torch.inference_mode():
        output_tokens = model.generate(**inputs, **generation_options)

    # 入力部分を除き、新しく生成された応答だけを取り出します。
    prompt_length = inputs["input_ids"].shape[1]
    response_tokens = output_tokens[0][prompt_length:]
    return tokenizer.decode(response_tokens, skip_special_tokens=True).strip()


def _generate_with_gguf(
    model: Any,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    """llama.cppでチャット形式の応答を生成します。"""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    result = model.create_chat_completion(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return str(result["choices"][0]["message"].get("content") or "").strip()


def infer_with_local(
    model_id: str = "",
    system_prompt: str = "",
    user_prompt: str = "",
    temperature: float = 0.5,
    max_tokens: int = 1024,
    timeout_seconds: float = 60,
    loaded_model: tuple[str, Any] | None = None,
) -> LocalResult:
    """ロード済みモデルで推論し、成功・失敗を共通の結果形式で返します。

    ``loaded_model`` はmodel_loader.load_modelの戻り値です。省略時は
    model_loaderを呼び出します（直接の利用にも対応します）。
    """
    # API実装と同じ引数を受け取ります。ローカル推論ではタイムアウトは強制しません。
    _ = timeout_seconds
    started = time.perf_counter()

    try:
        if not model_id and loaded_model is None:
            raise ValueError("model_id must not be empty")

        backend, loaded = loaded_model or load_model(model_id)
        if backend == "gguf":
            response = _generate_with_gguf(
                loaded, system_prompt, user_prompt, temperature, max_tokens
            )
        else:
            model, tokenizer = loaded
            response = _generate_with_transformers(
                model, tokenizer, system_prompt, user_prompt, temperature, max_tokens
            )

        return LocalResult(
            status="success",
            response=response,
            latency_seconds=time.perf_counter() - started,
            error_type="",
            error_message="",
        )
    except Exception as exc:
        return LocalResult(
            status="error",
            response="",
            latency_seconds=time.perf_counter() - started,
            error_type=type(exc).__name__,
            error_message=str(exc),
        )


if __name__ == "__main__":
    result = infer_with_local(
        model_id="Qwen/Qwen3.5-2B",
        system_prompt="あなたは親切なアシスタントです。",
        user_prompt="こんにちは",
        temperature=0.5,
        max_tokens=100,
    )
    print(result)
