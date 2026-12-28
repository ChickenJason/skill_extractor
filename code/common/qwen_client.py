"""Retrying Qwen and OpenAI chat client using OpenAI-compatible APIs."""

from __future__ import annotations

import logging
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Sequence, TypeVar

from common.reflection_render import normalized_usage


logger = logging.getLogger(__name__)
T = TypeVar("T")


def normalize_provider(provider: str) -> str:
    if isinstance(provider, str):
        name = provider.strip().lower()
        if name in {"qwen", "aliyun-model-studio", "dashscope"}:
            return "qwen"
        if name in {"openai", "chatgpt"}:
            return "openai"
    raise ValueError(
        "Unknown provider; expected qwen, aliyun-model-studio, dashscope, openai, or chatgpt"
    )


@dataclass(frozen=True)
class QwenSettings:
    chat_model: str
    base_url: str
    enable_thinking: bool = False
    structured_output: bool = True
    timeout_seconds: float = 120.0
    max_retries: int = 5
    retry_initial_seconds: float = 1.0
    provider: str = "qwen"
    response_schema: dict[str, Any] | None = None
    response_schema_name: str = "response"

    def __post_init__(self) -> None:
        object.__setattr__(self, "provider", normalize_provider(self.provider))
        if self.response_schema is not None:
            if self.provider != "openai":
                raise ValueError("response_schema requires the openai provider")
            if self.structured_output is not True:
                raise ValueError("response_schema requires structured_output=true")
            if not isinstance(self.response_schema, dict):
                raise TypeError("response_schema must be a JSON Schema object")
            if not isinstance(self.response_schema_name, str) or not self.response_schema_name:
                raise ValueError("response_schema_name must be non-empty")
            object.__setattr__(self, "response_schema", deepcopy(self.response_schema))

    @property
    def response_format(self) -> dict[str, Any] | None:
        """Resolve the wire format; an optional schema always uses strict mode."""
        if self.response_schema is not None:
            return {
                "type": "json_schema",
                "json_schema": {
                    "name": self.response_schema_name,
                    "strict": True,
                    "schema": deepcopy(self.response_schema),
                },
            }
        return {"type": "json_object"} if self.structured_output else None


class QwenRequestError(RuntimeError):
    def __init__(self, message: str, *, attempts: int, retriable: bool,
                 response_content: str | None = None, fatal: bool = False) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.retriable = retriable
        self.response_content = response_content
        self.fatal = fatal


def _object_value(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _usage_value(usage: Any) -> dict[str, int]:
    details = _object_value(usage, "prompt_tokens_details")
    cached = _object_value(details, "cached_tokens")
    if cached is None:
        cached = _object_value(usage, "cached_tokens", 0)
    counts = {key: _object_value(usage, key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    counts["cached_tokens"] = cached
    return normalized_usage({key: value for key, value in counts.items() if value is not None})


def _safe_error_text(error: BaseException, api_key: str) -> str:
    text = str(error)
    return text.replace(api_key, "<redacted>") if api_key else text


def _is_retriable(error: BaseException) -> bool:
    if isinstance(error, (TimeoutError, ConnectionError)):
        return True
    status_code = getattr(error, "status_code", None)
    if status_code == 429 or (isinstance(status_code, int) and status_code >= 500):
        return True
    if isinstance(status_code, int) and 400 <= status_code < 500:
        return False

    name = error.__class__.__name__
    return name in {
        "APIConnectionError",
        "APITimeoutError",
        "InternalServerError",
        "RateLimitError",
        "ServiceUnavailableError",
    }


def expected_request_error(exc):
    if isinstance(exc, QwenRequestError):
        cause = exc.__cause__
        if exc.fatal or (cause is not None and not _is_retriable(cause)
                         and exc.response_content is None):
            return False
        return exc.retriable or exc.response_content is not None
    return _is_retriable(exc)


class QwenClient:
    """Small client wrapper with bounded retries and serializable responses."""

    def __init__(
        self,
        *,
        api_key: str,
        settings: QwenSettings,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise ValueError("api_key must be non-empty")
        if not settings.base_url:
            raise ValueError("base_url must be non-empty")
        if settings.max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        self._api_key = api_key
        self.settings = settings
        self._client = client
        self._sleep = sleep

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as error:
                raise RuntimeError(
                    "The online stage requires the 'openai' package. "
                    "Install 'openai>=2,<3' first."
                ) from error
            self._client = OpenAI(
                api_key=self._api_key,
                base_url=self.settings.base_url.rstrip("/"),
                timeout=self.settings.timeout_seconds,
                max_retries=0,
            )
        return self._client

    def close(self) -> None:
        """Release an initialized HTTP client without triggering lazy creation."""
        close = getattr(self._client, "close", None)
        if callable(close):
            close()
        self._client = None

    def _retry(self, operation: Callable[[], T], operation_name: str) -> tuple[T, int]:
        delay = self.settings.retry_initial_seconds
        for attempt in range(1, self.settings.max_retries + 1):
            try:
                return operation(), attempt
            except Exception as error:
                retriable = _is_retriable(error)
                if not retriable and not isinstance(getattr(error, "status_code", None), int):
                    raise
                safe_text = _safe_error_text(error, self._api_key)
                if not retriable or attempt == self.settings.max_retries:
                    raise QwenRequestError(
                        f"{operation_name} failed after {attempt} attempt(s): {safe_text}",
                        attempts=attempt,
                        retriable=retriable, fatal=not retriable,
                    ) from error
                logger.warning(
                    "%s failed on attempt %s/%s: %s",
                    operation_name,
                    attempt,
                    self.settings.max_retries,
                    safe_text,
                )
                self._sleep(delay)
                delay = min(delay * 2, 16.0)
        raise AssertionError("retry loop exited unexpectedly")

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        model: str | None = None,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": model or self.settings.chat_model,
            "messages": list(messages),
            "temperature": temperature,
            "stream": False,
        }
        if self.settings.provider == "qwen":
            request["max_tokens"] = max_tokens
            request["extra_body"] = {"enable_thinking": self.settings.enable_thinking}
        else:
            # Keep the public/config max_tokens name for existing runs and callers.
            request["max_completion_tokens"] = max_tokens
            if request["model"] in {"gpt-6-luna", "gpt-6-sol"}:
                # Keep these sampling runs in non-reasoning mode so the configured
                # temperature is sent with an explicit reasoning setting.
                request["reasoning_effort"] = "none"
        response_format = self.settings.response_format
        if response_format is not None:
            request["response_format"] = response_format

        started = time.perf_counter()
        client = self.client
        response, attempts = self._retry(
            lambda: client.chat.completions.create(**request),
            "Chat completion",
        )
        latency_ms = round((time.perf_counter() - started) * 1000)

        choices = _object_value(response, "choices", [])
        if not choices:
            raise QwenRequestError(
                "Chat completion returned no choices",
                attempts=attempts,
                retriable=False, response_content="",
            )
        choice = choices[0]
        message = _object_value(choice, "message")
        content = _object_value(message, "content")
        refusal = _object_value(message, "refusal")
        if refusal:
            reason = str(refusal).replace(self._api_key, "<redacted>")
            reply = content if isinstance(content, str) and content else reason
            raise QwenRequestError(
                "Chat completion refused: " + reason,
                attempts=attempts,
                retriable=False,
                response_content=reply.replace(self._api_key, "<redacted>"),
            )
        usage = _object_value(response, "usage")
        try:
            usage_value = _usage_value(usage)
        except ValueError as error:
            raise QwenRequestError(
                str(error), attempts=attempts, retriable=False,
                response_content=content.replace(self._api_key, "<redacted>") if isinstance(content, str) else None,
            ) from error
        return {
            "content": content or "",
            "finish_reason": _object_value(choice, "finish_reason"),
            "latency_ms": latency_ms,
            "attempts": attempts,
            "response_id": _object_value(response, "id"),
            "response_format": response_format,
            "usage": usage_value,
        }
