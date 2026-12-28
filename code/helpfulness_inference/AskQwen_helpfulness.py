"""Three-stage, per-query Qwen conversation for helpfulness Skill extraction."""

from __future__ import annotations

from typing import Any, Callable

from common.qwen_client import expected_request_error
from common.failed_responses import format_failure, request_failure
from common.io_utils import redact_secrets, utc_now
from common.run_contract import STAGES
from common.skill_spans import parse_response_with_reconstruction
from helpfulness_inference.core import parse_stage1, parse_stage2, saved_stage3_prompt


def run_conversation(
    client: Any, prompt_record: dict[str, Any], generation: dict[str, Any],
    *, secrets: list[str] | None = None, on_stage: Callable[[str], None] | None = None,
    include_audit: bool = True,
) -> dict[str, Any]:
    """Run an isolated conversation, optionally returning only the sample outcome."""
    from helpfulness_inference.core import MAX_REASON_WORDS
    if type(prompt_record.get("max_reason_words")) is not int or prompt_record["max_reason_words"] != MAX_REASON_WORDS:
        raise ValueError("Invalid max_reason_words")
    messages: list[dict[str, str]] = []
    responses = dict.fromkeys(STAGES) if include_audit else None
    parsed = dict.fromkeys(STAGES) if include_audit else None
    result: dict[str, Any] = {
        "status": "complete", "prediction": None, "error": None,
    }
    if include_audit:
        result.update(idx=prompt_record["idx"], created_at=utc_now(),
                      responses=responses, parsed=parsed, stage3_prompt=None)
    for stage in STAGES:
        if on_stage is not None:
            on_stage(stage)
        if stage == "stage3":
            prompt = saved_stage3_prompt(prompt_record)
            if include_audit:
                result["stage3_prompt"] = prompt
        else:
            prompt = prompt_record["prompts"][stage]
        messages.append({"role": "user", "content": prompt})
        try:
            raw = client.chat(
                messages, temperature=float(generation["temperature"]),
                max_tokens=int(generation["max_tokens"]),
            )
        except Exception as error:
            if not expected_request_error(error):
                raise
            if not include_audit:
                return {**request_failure(stage, error, secrets), "prediction": None}
            result["status"] = "request_error"
            result["error"] = {
                "stage": stage, "type": type(error).__name__,
                "message": redact_secrets(str(error), secrets or []),
            }
            result["error"]["attempts"] = getattr(error, "attempts", None)
            return result
        if include_audit:
            responses[stage] = raw
        content = raw.get("content") if isinstance(raw, dict) else None
        if stage == "stage1" and not include_audit:
            messages.append({"role": "assistant", "content": content if isinstance(content, str) else ""})
            continue
        try:
            if stage == "stage1":
                parsed[stage] = {**parse_stage1(content), "validation_status": "valid"}
            elif stage == "stage2":
                stage2_result = parse_stage2(
                    content, prompt_record["example_id_map"],
                    max_reason_words=prompt_record["max_reason_words"],
                )
                if include_audit:
                    parsed[stage] = stage2_result
            else:
                prediction, reconstruction = parse_response_with_reconstruction(
                    stage, content, prompt_record["sentence"]
                )
                if include_audit:
                    parsed[stage] = {**prediction, "reconstruction": reconstruction}
                result["prediction"] = prediction
        except ValueError as error:
            if stage == "stage1":
                parsed[stage] = {
                    "validation_status": "invalid",
                    "error": {"type": type(error).__name__, "message": str(error)},
                }
                messages.append({"role": "assistant", "content": content if isinstance(content, str) else ""})
                continue
            if not include_audit:
                return {**format_failure(stage, error, content, secrets), "prediction": None}
            result["status"] = "format_error"
            result["error"] = {
                "stage": stage, "type": type(error).__name__,
                "message": redact_secrets(str(error), secrets or []),
            }
            result["prediction"] = None
            return result
        messages.append({"role": "assistant", "content": content})
    return result
