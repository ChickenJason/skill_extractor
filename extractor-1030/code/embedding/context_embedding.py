"""Generate 1536-dimensional Qwen context embeddings for text."""

from __future__ import annotations

import math
import os
from typing import Any, Sequence


MODEL = "qwen3.7-text-embedding"
DIMENSIONS = 1536
MAX_BATCH_SIZE = 20


def create_client() -> Any:
    """Create an OpenAI-compatible Model Studio client from the environment."""

    api_key = os.getenv("DASHSCOPE_API_KEY")
    base_url = os.getenv("DASHSCOPE_BASE_URL")
    if not api_key:
        raise ValueError("DASHSCOPE_API_KEY is not set")
    if not base_url:
        raise ValueError("DASHSCOPE_BASE_URL is not set")
    try:
        from openai import OpenAI
    except ImportError as error:
        raise RuntimeError("Install 'openai>=2,<3' to generate embeddings") from error

    return OpenAI(
        api_key=api_key,
        base_url=base_url.rstrip("/"),
        timeout=120.0,
        max_retries=5,
    )


def _field(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def embed_texts(texts: Sequence[str], *, client: Any | None = None) -> list[list[float]]:
    """Embed 0 to 20 texts, returning vectors in input order."""

    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
        raise TypeError("texts must be a sequence of strings")
    if len(texts) > MAX_BATCH_SIZE:
        raise ValueError(f"A request may contain at most {MAX_BATCH_SIZE} texts")
    for position, value in enumerate(texts):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"texts[{position}] must be a non-empty string")
    if not texts:
        return []

    sdk = client if client is not None else create_client()
    response = sdk.embeddings.create(
        model=MODEL,
        input=list(texts),
        dimensions=DIMENSIONS,
        encoding_format="float",
    )
    data = _field(response, "data")
    if not isinstance(data, (list, tuple)) or len(data) != len(texts):
        raise ValueError("Embedding response has an unexpected number of items")

    ordered: list[list[float] | None] = [None] * len(texts)
    for item in data:
        index = _field(item, "index")
        if type(index) is not int or not 0 <= index < len(texts):
            raise ValueError(f"Embedding response has an invalid index: {index!r}")
        if ordered[index] is not None:
            raise ValueError(f"Embedding response has a duplicate index: {index}")
        vector = _field(item, "embedding")
        if not isinstance(vector, (list, tuple)) or len(vector) != DIMENSIONS:
            raise ValueError(f"Embedding at index {index} must have {DIMENSIONS} values")
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in vector):
            raise ValueError(f"Embedding at index {index} contains a non-finite or non-numeric value")
        ordered[index] = [float(value) for value in vector]

    if any(vector is None for vector in ordered):
        raise ValueError("Embedding response is missing an input index")
    return [vector for vector in ordered if vector is not None]


def embed_text(text: str, *, client: Any | None = None) -> list[float]:
    """Embed one sentence or word as a 1536-dimensional float vector."""

    return embed_texts([text], client=client)[0]
