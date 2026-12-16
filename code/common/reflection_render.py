"""Shared reflection request rendering and usage bookkeeping."""

from __future__ import annotations

from typing import Any

USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens")


def empty_usage() -> dict[str, int]:
    return {key: 0 for key in USAGE_FIELDS}


def normalized_usage(usage: Any | None = None) -> dict[str, int]:
    if usage is None:
        return empty_usage()
    if not isinstance(usage, dict):
        raise ValueError("Invalid token usage")
    counts = empty_usage()
    for key, value in usage.items():
        if isinstance(value, str) and value.isdecimal():
            value = int(value)
        counts[key] = value
    if not valid_usage_counts(counts):
        raise ValueError("Invalid token usage")
    return counts


def valid_usage_counts(counts):
    return (isinstance(counts, dict) and set(counts) == set(USAGE_FIELDS)
            and all(type(n) is int and n >= 0 for n in counts.values()))


def empty_usage_summary():
    return {"calls": 0, **empty_usage(), "uncached_tokens": 0, "cache_hit_rate": None}


def accumulate_usage(summary, usage):
    summary["calls"] += 1
    for field in USAGE_FIELDS:
        summary[field] += usage[field]
    prompt, cached = summary["prompt_tokens"], summary["cached_tokens"]
    summary["uncached_tokens"] = prompt - cached
    summary["cache_hit_rate"] = cached / prompt if prompt else None


def record_reflection_usage(manifest: dict[str, Any], prompt: dict[str, Any], usage: Any | None) -> dict[str, Any]:
    item = normalized_usage(usage)
    for key, value in item.items():
        manifest["usage_all_attempts"][key] += value
    manifest["usage_requests"].append({
        "idx": prompt["idx"],
        "round": prompt["round"],
        "stage": prompt["stage"],
        "usage": item,
    })
    return manifest


def render_reflection_messages(prefix: str, workspace: str, stage_task: str) -> list[dict[str, str]]:
    """Assemble API messages. Role split lives here; already-emitted prefix bytes must stay unchanged."""
    if not all(isinstance(part, str) for part in (prefix, workspace, stage_task)):
        raise TypeError("prefix, workspace, and stage_task must be strings")
    return [
        {"role": "system", "content": prefix},
        {"role": "user", "content": workspace},
        {"role": "user", "content": stage_task},
    ]
