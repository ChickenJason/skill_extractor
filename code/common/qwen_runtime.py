"""Shared Qwen/OpenAI credentials and JSON-object client configuration."""

from __future__ import annotations

import math
import os
from typing import Any, Callable

from common.io_utils import require
from common.qwen_client import QwenClient, QwenSettings, normalize_provider


def inherited_request(settings, args, *, default_temperature=None):
    """Apply CLI overrides without mutating the frozen upstream settings."""
    model, generation = dict(settings["model"]), dict(settings["generation"])
    if args.model is not None:
        model["name"] = args.model
    if args.max_tokens is not None:
        generation["max_tokens"] = args.max_tokens
    if default_temperature is not None:
        generation["temperature"] = default_temperature if args.temperature is None else args.temperature
    return model, generation


def check_resume_request(args, settings, *options):
    """Check only explicitly supplied overrides, leaving the worker count adjustable."""
    values = {**settings, **settings["generation"], "model": settings["model"]["name"]}
    for key in ("limit", "model", "max_tokens", *options):
        requested = getattr(args, key)
        require(requested is None or requested == values[key], f"Resume {key} conflicts")


def validate_settings(settings):
    """Validate the persisted request fields. The provider lives in the run header."""
    require(isinstance(settings, dict), "Missing branch settings")
    model, generation = settings.get("model"), settings.get("generation")
    require(isinstance(model, dict) and set(model) == {"name", "enable_thinking", "structured_output"}
            and isinstance(model["name"], str) and model["name"].strip()
            and model["enable_thinking"] is False and model["structured_output"] is True,
            "Invalid model configuration")
    require(isinstance(generation, dict)
            and set(generation) == {"temperature", "timeout_seconds", "max_tokens", "max_retries"},
            "Invalid generation configuration")
    for key in ("max_tokens", "max_retries"):
        require(type(generation[key]) is int and generation[key] > 0, f"Invalid {key}")
    for key in ("temperature", "timeout_seconds"):
        require(type(generation[key]) in (int, float) and math.isfinite(generation[key]),
                f"Invalid {key}")
    require(generation["temperature"] >= 0 and generation["timeout_seconds"] > 0,
            "Invalid generation bounds")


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
                return normalize_provider(provider["name"])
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
