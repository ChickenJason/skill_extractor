"""Shared Stage 3 Skill tag parsing and bounded mojibake reconstruction."""

from __future__ import annotations

import json
from typing import Any

from common.io_utils import require
from self_annotator.parse_answers import (
    inline_annotation_text,
    project_tagged_spans,
    scan_inline_tags,
)

PARSER_VERSION = "skill-trf-stage3-mojibake-v1"

_UNDEFINED_CP1252 = {0x81, 0x8D, 0x8F, 0x90, 0x9D}
_MOJIBAKE_REPLACEMENTS = {
    chr(code): {bytes([code]).decode("cp1252")}
    for code in range(0x80, 0xA0) if code not in _UNDEFINED_CP1252
}
for code in (0x91, 0x92):
    _MOJIBAKE_REPLACEMENTS[chr(code)].add("'")
for code in (0x93, 0x94):
    _MOJIBAKE_REPLACEMENTS[chr(code)].add('"')
for code in (0x96, 0x97):
    _MOJIBAKE_REPLACEMENTS[chr(code)].add("-")


def canonical_prediction(sentence, prediction):
    require(isinstance(prediction, dict) and type(prediction.get("has_skill")) is bool,
            "Prediction must have boolean has_skill")
    spans = prediction.get("spans")
    require(isinstance(spans, list) and prediction["has_skill"] == bool(spans),
            "Prediction has_skill/spans mismatch")
    cleaned = []
    for span in spans:
        require(isinstance(span, dict), "Invalid span")
        start, end = span.get("start"), span.get("end")
        require(type(start) is int and type(end) is int and 0 <= start < end <= len(sentence),
                "Invalid span offsets")
        require(span.get("text") == sentence[start:end] and bool(span["text"].strip()),
                "Span text differs from the original sentence")
        cleaned.append({"start": start, "end": end, "text": span["text"]})
    cleaned.sort(key=lambda s: (s["start"], s["end"]))
    require(all(a["end"] <= b["start"] for a, b in zip(cleaned, cleaned[1:])),
            "Overlapping spans")
    return {"has_skill": bool(cleaned), "spans": cleaned}


def _allowed_mojibake_repairs(source: str, reconstructed: str) -> list[dict[str, Any]]:
    if len(source) != len(reconstructed):
        raise ValueError("Stage 3 reconstruction has an insertion or deletion")
    replacements = []
    for offset, (original, model) in enumerate(zip(source, reconstructed)):
        if original == model:
            continue
        if model not in _MOJIBAKE_REPLACEMENTS.get(original, ()):
            raise ValueError(f"Stage 3 changed non-mojibake text at offset {offset}")
        replacements.append({"offset": offset, "source": original, "model": model})
    return replacements


def parse_response_with_reconstruction(
    stage: str, content: str, sentence: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if stage != "stage3":
        raise ValueError(f"Unknown stage: {stage}")
    prediction, reconstruction, _ = parse_stage3_with_annotation(content, sentence)
    return prediction, reconstruction


def parse_stage3_with_annotation(
    content: str, sentence: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Return the prediction, audit and original decoded annotation in one pass."""
    try:
        value = json.loads(content)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"stage3 is not a JSON object: {error}") from error
    if not isinstance(value, dict):
        raise ValueError("stage3 must be a JSON object")
    reconstructed, spans = scan_inline_tags(inline_annotation_text(value))
    if reconstructed == sentence:
        reconstruction = {"status": "exact", "replacements": []}
    else:
        # Handle cases where the source contains mojibake and the LLM silently repairs it.
        replacements = _allowed_mojibake_repairs(sentence, reconstructed)
        if any(sentence[span["start"]:span["end"]] != span["text"] for span in spans):
            raise ValueError("Stage 3 changed text inside a Skill tag")
        spans = project_tagged_spans(spans, sentence)
        reconstruction = {"status": "projected", "replacements": replacements}
    if any(not span["text"].strip() for span in spans):
        raise ValueError("stage3 Skill tags cannot contain only whitespace")
    return {"has_skill": bool(spans), "spans": spans}, reconstruction, value
