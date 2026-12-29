"""Request and validate the TRF Stage 4 evidence review."""  # noqa: N999 - Public module path.

from __future__ import annotations

import time
from copy import deepcopy
from math import isfinite
from typing import Any

from common.io_utils import redact_secrets, require, utc_now
from common.reflection_render import empty_usage, valid_usage_counts
from common.skill_spans import parse_response_with_reconstruction


def check_stage4_response(raw):
    require(isinstance(raw, dict) and isinstance(raw.get("content"), str),
            "Missing model response text")
    latency, usage = raw.get("latency_ms", 0), raw.get("usage", {})
    if (type(latency) not in (int, float) or latency < 0 or (type(latency) is float and not isfinite(latency))
            or not isinstance(usage, dict) or not valid_usage_counts({**empty_usage(), **usage})):
        raise ValueError("Invalid response metadata")


def run_stage4(client: Any, prompt: dict[str, Any], generation: dict[str, Any],
               *, secrets: list[str] | None = None) -> dict[str, Any]:
    messages = deepcopy(prompt["messages"])
    pairs = len(messages) // 2
    if pairs not in (2, 3) or [m["role"] for m in messages] != ["user", "assistant"] * pairs + ["user"]:
        raise ValueError("Step requires all preceding successful messages plus one user message")
    result = {"idx": prompt["idx"], "created_at": utc_now(), "status": "complete",
              "messages": deepcopy(messages), "responses": {"stage4": None},
              "parsed": {"stage4": None}, "prediction": None, "error": None,
              "reconstruction": {"status": "not_attempted"}}
    started = time.perf_counter()
    try:
        raw = client.chat(messages, temperature=float(generation["temperature"]),
                          max_tokens=int(generation["max_tokens"]))
        check_stage4_response(raw)
    except Exception as error:  # noqa: BLE001 - Store provider failures in the Stage 4 attempt.
        result["status"] = "request_error"
        result["error"] = {"stage": "stage4", "type": type(error).__name__,
                           "message": redact_secrets(str(error), secrets or []),
                           "attempts": getattr(error, "attempts", None)}
    else:
        result["responses"]["stage4"] = raw
        try:
            prediction, audit = parse_response_with_reconstruction(raw.get("content"), prompt["sentence"])
            result["prediction"] = prediction
            result["parsed"]["stage4"] = {**prediction, "reconstruction": audit}
            result["reconstruction"] = audit
        except (ValueError, TypeError) as error:
            result["status"] = "format_error"
            result["error"] = {"stage": "stage4", "type": type(error).__name__, "message": str(error)}
            result["reconstruction"] = {"status": "rejected", "error": str(error)}
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
    return result
