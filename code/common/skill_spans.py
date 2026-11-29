"""Shared Stage 3 Skill tag parsing and bounded mojibake reconstruction."""

from __future__ import annotations

import json
from typing import Any

from self_annotator.parse_answers import (
    recover_exact_tag_payloads,
    scan_inline_tags,
    validate_inline_annotation,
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
    try:
        value = json.loads(content)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"{stage} is not a JSON object: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{stage} must be a JSON object")
    try:
        spans = validate_inline_annotation(value, sentence)["spans"]
        reconstruction = {"status": "exact", "replacements": []}
    except ValueError as error:
        if str(error) != "Removing skill tags must reconstruct the original sentence exactly":
            raise
        # Handle cases where the source contains mojibake and the LLM silently repairs it.
        reconstructed, tagged_spans = scan_inline_tags(value["annotated_sentence"])
        replacements = _allowed_mojibake_repairs(sentence, reconstructed)
        if any(sentence[span["start"]:span["end"]] != span["text"] for span in tagged_spans):
            raise ValueError("Stage 3 changed text inside a Skill tag") from error
        spans, _ = recover_exact_tag_payloads(value["annotated_sentence"], sentence)
        reconstruction = {"status": "projected", "replacements": replacements}
    if any(not span["text"].strip() for span in spans):
        raise ValueError("stage3 Skill tags cannot contain only whitespace")
    return {"has_skill": bool(spans), "spans": spans}, reconstruction


def parse_response(stage: str, content: str, sentence: str) -> dict[str, Any]:
    prediction, _ = parse_response_with_reconstruction(stage, content, sentence)
    return prediction
