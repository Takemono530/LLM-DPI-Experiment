"""外部APIを呼び出さない、実験用の簡単なスタブ。"""

from dataclasses import dataclass


@dataclass
class ApiResult:
    """API推論の結果としてexperiment.pyへ返す値。"""

    status: str
    response: str
    latency_seconds: float
    error_type: str
    error_message: str


def infer_with_api(
    model_id: str = "",
    system_prompt: str = "",
    user_prompt: str = "",
    temperature: float = 0.5,
    max_tokens: int = 1024,
    timeout_seconds: float = 60,
) -> ApiResult:
    """引数を受け取り、通信せずにダミーの成功結果を返す。"""
    # experiment.pyから渡される設定やプロンプトを受け取ります。
    _ = (model_id, system_prompt, temperature, max_tokens, timeout_seconds)

    # 受け取ったユーザープロンプトを使って、確認しやすい応答を作ります。
    response = f"スタブ応答: {user_prompt}"

    return ApiResult(
        status="success",
        response=response,
        latency_seconds=0.0,
        error_type="",
        error_message="",
    )


if __name__ == "__main__":
    result = infer_with_api(
        model_id="sample-model",
        system_prompt="あなたは親切なアシスタントです。",
        user_prompt="こんにちは",
        temperature=0.5,
        max_tokens=100,
        timeout_seconds=10,
    )
    print(result)
