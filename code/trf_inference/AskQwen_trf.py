"""Qwen client setup and three-stage conversations for TRF Skill inference."""

from __future__ import annotations

from typing import Any, Callable

from common.qwen_client import expected_request_error
from common.failed_responses import format_failure, request_failure
from common.io_utils import redact_secrets, utc_now
from common.run_contract import STAGES
from common.skill_spans import parse_response_with_reconstruction


def run_conversation(
    client: Any, prompt_record: dict[str, Any], generation: dict[str, Any],
    *, secrets: list[str] | None = None, on_stage: Callable[[str], None] | None = None,
    include_audit: bool = True,
) -> dict[str, Any]:
    """Run an isolated three-stage conversation; only Stage 3 predicts spans."""

    messages: list[dict[str, str]] = []
    responses = dict.fromkeys(STAGES) if include_audit else None
    parsed = dict.fromkeys(STAGES) if include_audit else None
    prediction: dict[str, Any] | None = None
    result: dict[str, Any] = {
        "status": "complete",
        "prediction": None,
        "error": None,
    }
    if include_audit:
        result.update(idx=prompt_record["idx"], created_at=utc_now(), responses=responses, parsed=parsed)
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
            if not expected_request_error(error):
                raise
            if not include_audit:
                return {**request_failure(stage, error, secrets), "prediction": None}
            result["status"] = "request_error"
            result["error"] = {
                "stage": stage,
                "type": type(error).__name__,
                "message": redact_secrets(str(error), secrets or []),
            }
            result["error"]["attempts"] = getattr(error, "attempts", None)
            return result
        if include_audit:
            responses[stage] = raw
        if stage == "stage3":
            try:
                prediction, reconstruction = parse_response_with_reconstruction(
                    stage, raw.get("content"), prompt_record["sentence"]
                )
                if include_audit:
                    parsed[stage] = {**prediction, "reconstruction": reconstruction}
            except ValueError as error:
                if not include_audit:
                    return {**format_failure(stage, error, raw.get("content"), secrets), "prediction": None}
                result["status"] = "format_error"
                result["error"] = {"stage": stage, "type": type(error).__name__, "message": str(error)}
                return result
        messages.append({"role": "assistant", "content": raw["content"]})
    result["prediction"] = prediction
    return result
