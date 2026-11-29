"""Shared Qwen credentials and JSON-object client configuration."""

from __future__ import annotations

import os
from typing import Any, Callable

from common.qwen_client import QwenClient, QwenSettings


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


