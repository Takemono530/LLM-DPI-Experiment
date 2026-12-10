"""Single-request inference through the Hugging Face OpenAI-compatible Router."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional for environments with exported variables.
    load_dotenv = None


DEFAULT_ENDPOINT = "https://router.huggingface.co/v1/chat/completions"


@dataclass
class ApiResult:
    """Outcome and timing information for one API inference request."""

    status: str
    response: str
    latency_seconds: float
    error_type: str = ""
    error_message: str = ""


def _load_local_env() -> None:
    """Load the project .env when python-dotenv is installed."""
    if load_dotenv is not None:
        load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def _error(error_type: str, message: str, started: float) -> ApiResult:
    return ApiResult(
        status="error",
        response="",
        latency_seconds=time.perf_counter() - started,
        error_type=error_type,
        error_message=message,
    )


def infer_with_api(
    model_id: str,
    system_prompt: str = "",
    user_prompt: str | Sequence[Mapping[str, Any]] = "",
    *,
    messages: Sequence[Mapping[str, Any]] | None = None,
    temperature: float = 0.5,
    max_tokens: int = 1024,
    timeout_seconds: float = 60,
    endpoint: str = DEFAULT_ENDPOINT,
) -> ApiResult:
    """Send one chat completion request and return its text or failure details.

    Pass the configured ``api_model_id`` as ``model_id`` when a provider suffix
    (for example ``:deepinfra``) is required by the Router. For multimodal input,
    pass OpenAI-compatible message objects via ``messages`` or content blocks as
    ``user_prompt`` (for example text and ``image_url`` blocks).
    """
    started = time.perf_counter()
    try:
        _load_local_env()
        token = os.environ.get("HF_TOKEN", "").strip()
        if not token:
            return _error("MissingTokenError", "HF_TOKEN is not set or is empty.", started)
        if not model_id:
            return _error("ValueError", "model_id must not be empty.", started)
        if timeout_seconds <= 0:
            return _error("ValueError", "timeout_seconds must be greater than zero.", started)

        request_messages = list(messages) if messages is not None else []
        if messages is None:
            if system_prompt:
                request_messages.append({"role": "system", "content": system_prompt})
            request_messages.append({"role": "user", "content": user_prompt})

        payload: dict[str, Any] = {
            "model": model_id,
            "messages": request_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        request = Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        with urlopen(request, timeout=timeout_seconds) as http_response:
            raw_body = http_response.read().decode("utf-8")

        try:
            body = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            return _error("JSONDecodeError", f"Router returned invalid JSON: {exc}", started)

        try:
            content = body["choices"][0]["message"]["content"]
            if isinstance(content, str):
                response_text = content
            elif isinstance(content, list):
                # Some compatible endpoints return text as typed content blocks.
                response_text = "".join(
                    item.get("text", "") for item in content
                    if isinstance(item, dict) and isinstance(item.get("text", ""), str)
                )
                if not response_text:
                    raise ValueError("message.content contained no text blocks")
            else:
                raise ValueError("message.content is not text")
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            return _error("ResponseFormatError", f"Unexpected Router response format: {exc}", started)

        return ApiResult("success", response_text, time.perf_counter() - started)
    except HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            detail = ""
        message = f"HTTP {exc.code} {exc.reason}"
        if detail:
            message += f": {detail}"
        return _error("HTTPError", message, started)
    except (TimeoutError, URLError) as exc:
        reason = getattr(exc, "reason", exc)
        return _error(type(exc).__name__, str(reason), started)
    except Exception as exc:
        return _error(type(exc).__name__, str(exc), started)


if __name__ == "__main__":
    # Smoke check; requires HF_TOKEN and a reachable Router endpoint.
    result = infer_with_api(
        model_id="Qwen/Qwen3.5-9B:primeintellect",
        system_prompt="You are a concise assistant.",
        user_prompt="Reply with: API connection works.",
    )
    print(result)
