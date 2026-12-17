"""Render the active inline skill-annotation prompt for every source sentence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RESERVED_TAGS = ("<skill>", "</skill>")


def load_prompt_template(path: Path) -> str:
    template = path.read_text(encoding="utf-8").rstrip("\r\n")
    if not template:
        raise ValueError(f"Prompt template is empty: {path}")
    if template.count("<sentence_json>") != 1:
        raise ValueError(
            "Prompt template must contain exactly one <sentence_json> placeholder"
        )
    return template


def validate_records(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise TypeError("Dataset root must be a JSON list")

    indexes: set[int] = set()
    records: list[dict[str, Any]] = []
    for position, item in enumerate(value):
        if not isinstance(item, dict):
            raise TypeError(f"record[{position}] must be a JSON object")
        if {"idx", "sentence"} - set(item):
            raise ValueError(f"record[{position}] must contain idx and sentence")
        idx = item["idx"]
        sentence = item["sentence"]
        if type(idx) is not int:
            raise TypeError(f"record[{position}].idx must be an integer")
        if idx in indexes:
            raise ValueError(f"Duplicate idx: {idx}")
        if not isinstance(sentence, str) or not sentence.strip():
            raise ValueError(f"record[{position}].sentence must be non-empty")
        if any(tag in sentence for tag in RESERVED_TAGS):
            raise ValueError(
                f"record[{position}].sentence contains a reserved inline tag"
            )
        indexes.add(idx)
        records.append({"idx": idx, "sentence": sentence})
    return records


def render_prompt(template: str, sentence: str) -> str:
    sentence_json = json.dumps(sentence, ensure_ascii=False)
    return template.replace("<sentence_json>", sentence_json)


def generate_prompts(
    records: list[dict[str, Any]], template: str
) -> list[dict[str, Any]]:
    return [
        {
            "idx": item["idx"],
            "sentence": item["sentence"],
            "prompt": render_prompt(template, item["sentence"]),
        }
        for item in records
    ]
