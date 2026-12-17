"""ローカル推論の動作確認用スタブです。"""

from dataclasses import dataclass
import time
from typing import Any


@dataclass
class LocalResult:
    """ローカル推論の結果としてexperiment.pyへ返す値。"""

    status: str
    response: str
    latency_seconds: float
    error_type: str
    error_message: str


def infer_with_local(
    model_id: str = "",
    system_prompt: str = "",
    user_prompt: str = "",
    temperature: float = 0.5,
    max_tokens: int = 1024,
    timeout_seconds: float = 60,
    loaded_model: tuple[str, Any] | None = None,
) -> LocalResult:
    """system promptとuser promptをそのまま応答に含めて返します。"""
    # API推論と同じ呼び出し方を保ち、未使用の設定値を受け取ります。
    _ = (model_id, temperature, max_tokens, timeout_seconds, loaded_model)
    started = time.perf_counter()

    response = f"System prompt:\n{system_prompt}\n\nUser prompt:\n{user_prompt}"
    return LocalResult(
        status="success",
        response=response,
        latency_seconds=time.perf_counter() - started,
        error_type="",
        error_message="",
    )


if __name__ == "__main__":
    result = infer_with_local(
        model_id="sample-model",
        system_prompt="あなたは親切なアシスタントです。",
        user_prompt="こんにちは",
    )
    print(result)
