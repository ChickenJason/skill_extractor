"""Shared reflection request rendering and usage bookkeeping."""

from __future__ import annotations

from typing import Any

USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens")


def empty_usage() -> dict[str, int]:
    return {key: 0 for key in USAGE_FIELDS}


def normalized_usage(usage: Any | None = None) -> dict[str, int]:
    source = usage or {}
    return {key: int(source.get(key, 0) or 0) for key in USAGE_FIELDS}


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
