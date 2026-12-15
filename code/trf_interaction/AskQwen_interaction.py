"""One durable evidence or reflection step; callers persist before advancing history."""

from __future__ import annotations

from copy import deepcopy
import time
from typing import Any

from common.io_utils import redact_secrets, utc_now
from common.reflection_render import normalized_usage
from common.skill_spans import parse_response_with_reconstruction, parse_stage3_with_annotation


def run_stage4(client: Any, prompt: dict[str, Any], generation: dict[str, Any],
               *, secrets: list[str] | None = None) -> dict[str, Any]:
    return _run_step(client, prompt, generation, stage="stage4", secrets=secrets)


def run_reflection_step(client: Any, prompt: dict[str, Any], generation: dict[str, Any],
                        *, secrets: list[str] | None = None) -> dict[str, Any]:
    stage = prompt["stage"]
    try:
        raw = client.chat(deepcopy(prompt["messages"]), temperature=float(generation["temperature"]),
                          max_tokens=int(generation["max_tokens"]))
    except Exception as error:
        return {"status": "request_error", "error": {"stage": stage, "type": type(error).__name__,
                "message": redact_secrets(str(error), secrets or [])}}
    try:
        content = raw["content"]
        if not isinstance(content, str):
            raise ValueError("Missing model response text")
        prediction = workspace_payload = None
        if stage == "stage3":
            prediction, _, workspace_payload = parse_stage3_with_annotation(content, prompt["sentence"])
    except (ValueError, TypeError, KeyError) as error:
        return {"status": "format_error", "error": {"stage": stage, "type": type(error).__name__,
                "message": redact_secrets(str(error), secrets or [])}}
    return {"status": "complete", "content": content, "prediction": prediction, "error": None,
            "workspace_payload": workspace_payload,
            "usage": normalized_usage((raw or {}).get("usage"))}


def _run_step(client: Any, prompt: dict[str, Any], generation: dict[str, Any],
              *, stage: str, secrets: list[str] | None) -> dict[str, Any]:
    messages = deepcopy(prompt["messages"])
    pairs = 3
    if len(messages) != 2 * pairs + 1 or [m["role"] for m in messages] != ["user", "assistant"] * pairs + ["user"]:
        raise ValueError("Step requires all preceding successful messages plus one user message")
    result = {"idx": prompt["idx"], "created_at": utc_now(), "status": "complete",
              "messages": deepcopy(messages), "responses": {stage: None},
              "parsed": {stage: None}, "prediction": None, "error": None,
              "reconstruction": {"status": "not_attempted"}}
    started = time.perf_counter()
    try:
        raw = client.chat(messages, temperature=float(generation["temperature"]),
                          max_tokens=int(generation["max_tokens"]))
    except Exception as error:
        result["status"] = "request_error"
        result["error"] = {"stage": stage, "type": type(error).__name__,
                           "message": redact_secrets(str(error), secrets or []),
                           "attempts": getattr(error, "attempts", None)}
    else:
        result["responses"][stage] = raw
        try:
            if stage in ("stage3", "stage4"):
                prediction, audit = parse_response_with_reconstruction("stage3", raw.get("content"), prompt["sentence"])
                result["prediction"] = prediction
                result["parsed"][stage] = {**prediction, "reconstruction": audit}
                result["reconstruction"] = audit
        except (ValueError, TypeError) as error:
            result["status"] = "format_error"
            result["error"] = {"stage": stage, "type": type(error).__name__, "message": str(error)}
            result["reconstruction"] = {"status": "rejected", "error": str(error)}
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
    return result
