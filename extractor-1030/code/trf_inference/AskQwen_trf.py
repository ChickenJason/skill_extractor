"""Qwen client setup and three-stage conversations for TRF Skill inference."""

from __future__ import annotations

import os
from typing import Any, Callable

from common.io_utils import redact_secrets, utc_now
from common.qwen_client import QwenClient, QwenSettings
from trf_inference.core import parse_response_with_reconstruction


STAGES = ("stage1", "stage2", "stage3")


def require_credentials() -> tuple[str, str]:
    """Read online credentials only when the runner needs a model call."""

    api_key = os.getenv("DASHSCOPE_API_KEY")
    base_url = os.getenv("DASHSCOPE_BASE_URL")
    if not api_key or not base_url:
        raise ValueError(
            "DASHSCOPE_API_KEY and DASHSCOPE_BASE_URL are required for online inference"
        )
    return api_key, base_url


def create_client(
    *, api_key: str, base_url: str, model: dict[str, Any],
    generation: dict[str, Any], client_factory: Callable[..., Any] | None = None,
) -> Any:
    """Construct the existing JSON-object Qwen client configuration."""

    settings = QwenSettings(
        chat_model=model["name"],
        base_url=base_url,
        enable_thinking=model["enable_thinking"],
        structured_output=model["structured_output"],
        timeout_seconds=generation["timeout_seconds"],
        max_retries=generation["max_retries"],
    )
    factory = client_factory if client_factory is not None else QwenClient
    return factory(api_key=api_key, settings=settings)


def run_conversation(
    client: Any, prompt_record: dict[str, Any], generation: dict[str, Any],
    *, secrets: list[str] | None = None, on_stage: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run an isolated three-stage conversation; only Stage 3 predicts spans."""

    messages: list[dict[str, str]] = []
    responses: dict[str, dict[str, Any] | None] = {stage: None for stage in STAGES}
    parsed: dict[str, dict[str, Any] | None] = {stage: None for stage in STAGES}
    prediction: dict[str, Any] | None = None
    result: dict[str, Any] = {
        "idx": prompt_record["idx"],
        "created_at": utc_now(),
        "status": "complete",
        "responses": responses,
        "parsed": parsed,
        "prediction": None,
        "error": None,
    }
    for stage in STAGES:
        if on_stage is not None:
            on_stage(stage)
        prompt = prompt_record["prompts"][stage]
        messages.append({"role": "user", "content": prompt})
        try:
            raw = client.chat(
                messages,
                temperature=float(generation["temperature"]),
                max_tokens=int(generation["max_tokens"]),
            )
        except Exception as error:
            result["status"] = "request_error"
            result["error"] = {
                "stage": stage,
                "type": type(error).__name__,
                "message": redact_secrets(str(error), secrets or []),
                "attempts": getattr(error, "attempts", None),
            }
            return result
        responses[stage] = raw
        if stage == "stage3":
            try:
                prediction, reconstruction = parse_response_with_reconstruction(
                    stage, raw.get("content"), prompt_record["sentence"]
                )
                parsed[stage] = {**prediction, "reconstruction": reconstruction}
            except (ValueError, TypeError) as error:
                result["status"] = "format_error"
                result["error"] = {"stage": stage, "type": type(error).__name__, "message": str(error)}
                return result
        messages.append({"role": "assistant", "content": raw["content"]})
    result["prediction"] = prediction
    return result
