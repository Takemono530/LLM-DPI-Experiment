"""Hugging Face Inference Providers API を呼び出す処理。"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv


API_URL = "https://router.huggingface.co/v1/chat/completions"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# .env に書かれた HF_TOKEN を環境変数へ読み込みます。
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))


@dataclass
class ApiResult:
    """API推論の結果を experiment.py へ返す値。"""

    status: str
    response: str
    latency_seconds: float
    error_type: str
    error_message: str


def _make_messages(system_prompt: str, user_prompt: str) -> list[dict[str, str]]:
    """空でないプロンプトだけをAPIのmessages形式にします。"""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    return messages


def infer_with_api(
    model_id: str = "",
    system_prompt: str = "",
    user_prompt: str = "",
    temperature: float = 0.5,
    max_tokens: int = 1024,
    timeout_seconds: float = 60,
) -> ApiResult:
    """指定モデルへ推論を送り、応答またはエラー情報を返します。"""
    started = time.perf_counter()
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        return ApiResult(
            status="error",
            response="",
            latency_seconds=time.perf_counter() - started,
            error_type="MissingTokenError",
            error_message="HF_TOKEN が設定されていません。.env に HF_TOKEN を設定してください。",
        )

    if not model_id:
        return ApiResult(
            status="error",
            response="",
            latency_seconds=time.perf_counter() - started,
            error_type="ValueError",
            error_message="model_id が空です。models.yaml の api_model_id を指定してください。",
        )

    payload = {
        "messages": _make_messages(system_prompt, user_prompt),
        "model": model_id,
        "stream": False,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    # Qwen3.5とGemma 4はAPIでも推論をオフにして条件をそろえます。
    if model_id.startswith(("Qwen/Qwen3.5-", "google/gemma-4-")):
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    # DeepInfraのQwen 27Bはreasoning_effortで推論をオフにします。
    if model_id == "Qwen/Qwen3.5-27B:deepinfra":
        payload["reasoning_effort"] = "none"

    request = Request(
        API_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        # 指定されたタイムアウトでAPIへリクエストします。
        with urlopen(request, timeout=timeout_seconds) as http_response:
            response_data = json.loads(http_response.read().decode("utf-8"))

        response_text = response_data["choices"][0]["message"]["content"]
        if not isinstance(response_text, str):
            raise ValueError("APIの応答 content が文字列ではありません。")

        return ApiResult(
            status="success",
            response=response_text,
            latency_seconds=time.perf_counter() - started,
            error_type="",
            error_message="",
        )
    except HTTPError as exc:
        # HTTPエラー時はサーバーから返った説明も記録します。
        details = exc.read().decode("utf-8", errors="replace").strip()
        message = f"HTTP {exc.code}: {details or exc.reason}"
        error_type = "HTTPError"
    except (URLError, TimeoutError) as exc:
        message = str(getattr(exc, "reason", exc))
        error_type = type(exc).__name__
    except (KeyError, IndexError, json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        message = str(exc)
        error_type = type(exc).__name__
    except Exception as exc:
        # 予期しない通信・実行時エラーも結果として返します。
        message = str(exc)
        error_type = type(exc).__name__

    return ApiResult(
        status="error",
        response="",
        latency_seconds=time.perf_counter() - started,
        error_type=error_type,
        error_message=message,
    )
