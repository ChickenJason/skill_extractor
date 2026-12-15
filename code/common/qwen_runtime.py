"""Shared Qwen/OpenAI credentials and JSON-object client configuration."""

from __future__ import annotations

import os
from typing import Any, Callable

from common.qwen_client import QwenClient, QwenSettings, normalize_provider


def _canonical_provider(name: str) -> str | None:
    try:
        return normalize_provider(name)
    except ValueError:
        return None


def resolve_provider(*sources: str | dict[str, Any] | None) -> str:
    """Resolve a chat provider from a name, model dict, config, or manifest."""

    for source in sources:
        if source is None or source == "":
            continue
        if isinstance(source, str):
            return normalize_provider(source)
        if not isinstance(source, dict):
            raise TypeError("provider source must be a string or a dict")
        model = source.get("model")
        if not isinstance(model, dict):
            settings = source.get("settings")
            if isinstance(settings, dict):
                model = settings.get("model")
        if isinstance(model, dict) and model.get("provider"):
            return normalize_provider(model["provider"])
        provider = source.get("provider")
        if isinstance(provider, str) and provider.strip():
            return normalize_provider(provider)
        if isinstance(provider, dict):
            if provider.get("resolved"):
                return normalize_provider(provider["resolved"])
            if provider.get("name"):
                mapped = _canonical_provider(provider["name"])
                if mapped is not None:
                    return mapped
    return "qwen"


def apply_resolved_provider(
    manifest: dict[str, Any],
    *sources: str | dict[str, Any] | None,
    name: str | None = None,
) -> str:
    """Write the canonical chat provider onto a run manifest, not compatibility."""

    resolved = resolve_provider(*sources)
    block = manifest.get("provider")
    if not isinstance(block, dict):
        block = {}
        manifest["provider"] = block
    if name is not None:
        block["name"] = name
    block["resolved"] = resolved
    block.setdefault("api_key", "<redacted>")
    block.setdefault("base_url", None)
    return resolved


def require_resume_provider(
    manifest: dict[str, Any],
    *current_sources: str | dict[str, Any] | None,
) -> str:
    """Reject a resume that would switch the recorded chat provider."""

    current = resolve_provider(*current_sources)
    provider = manifest.get("provider")
    saved = provider.get("resolved") if isinstance(provider, dict) else None
    if saved != current:
        raise ValueError(
            f"Cannot resume with chat provider {current!r}; "
            f"this run used {saved!r}. Use a new run-id."
        )
    return current


def require_credentials(provider: str | dict[str, Any] | None = "qwen") -> tuple[str, str]:
    """Read online credentials only when the runner needs a model call."""

    if resolve_provider(provider) == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for online inference")
        base_url = os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        return api_key, base_url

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
    """Construct a JSON-object chat client, defaulting to Qwen."""

    settings = QwenSettings(
        chat_model=model["name"],
        base_url=base_url,
        enable_thinking=model.get("enable_thinking", False),
        structured_output=model["structured_output"],
        timeout_seconds=generation["timeout_seconds"],
        max_retries=generation["max_retries"],
        provider=resolve_provider(model),
    )
    factory = client_factory if client_factory is not None else QwenClient
    return factory(api_key=api_key, settings=settings)
