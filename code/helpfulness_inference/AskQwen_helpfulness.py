"""Three-stage, per-query Qwen conversation for helpfulness Skill extraction."""

from __future__ import annotations

from typing import Any, Callable

from common.io_utils import redact_secrets, utc_now
from common.qwen_runtime import create_client, require_credentials, resolve_provider
from common.skill_spans import parse_response_with_reconstruction
from helpfulness_inference.core import (
    PROMPT_VERSION, build_stage3_prompt, parse_stage1, parse_stage2,
)


STAGES = ("stage1", "stage2", "stage3")


def run_conversation(
    client: Any, prompt_record: dict[str, Any], generation: dict[str, Any],
    *, secrets: list[str] | None = None, on_stage: Callable[[str], None] | None = None,
    include_audit: bool = True,
) -> dict[str, Any]:
    """Run an isolated conversation, optionally returning only the sample outcome."""
    messages: list[dict[str, str]] = []
    responses = dict.fromkeys(STAGES) if include_audit else None
    parsed = dict.fromkeys(STAGES) if include_audit else None
    stage2_result = None
    result: dict[str, Any] = {
        "status": "complete", "prediction": None, "error": None,
    }
    if include_audit:
        result.update(idx=prompt_record["idx"], created_at=utc_now(),
                      responses=responses, parsed=parsed, stage3_prompt=None)
    # Sampling validates the run's prompt version once when loading its manifest.
    if include_audit:
        prompt_version = prompt_record.get("prompt_version", PROMPT_VERSION)
        if prompt_version != PROMPT_VERSION:
            raise ValueError(f"Unsupported Helpfulness prompt version: {prompt_version}")
    for stage in STAGES:
        if on_stage is not None:
            on_stage(stage)
        if stage == "stage3":
            prompt = build_stage3_prompt(
                {"sentence": prompt_record["sentence"]},
                prompt_record["retrieval"], stage2_result,
            )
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
            result["status"] = "request_error"
            result["error"] = {
                "stage": stage, "type": type(error).__name__,
                "message": redact_secrets(str(error), secrets or []),
            }
            if include_audit:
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
                stage2_result = parse_stage2(content, prompt_record["example_id_map"])
                if include_audit:
                    parsed[stage] = stage2_result
            else:
                prediction, reconstruction = parse_response_with_reconstruction(
                    stage, content, prompt_record["sentence"]
                )
                if include_audit:
                    parsed[stage] = {**prediction, "reconstruction": reconstruction}
                result["prediction"] = prediction
        except (ValueError, TypeError) as error:
            if stage == "stage1":
                parsed[stage] = {
                    "validation_status": "invalid",
                    "error": {"type": type(error).__name__, "message": str(error)},
                }
                messages.append({"role": "assistant", "content": content if isinstance(content, str) else ""})
                continue
            result["status"] = "format_error"
            result["error"] = {
                "stage": stage, "type": type(error).__name__,
                "message": redact_secrets(str(error), secrets or []),
            }
            result["prediction"] = None
            return result
        messages.append({"role": "assistant", "content": content})
    return result
