"""Render the active inline skill-annotation prompt for every source sentence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common.io_utils import validate_sentence_records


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
    return validate_sentence_records(value, forbid_inline_tags=True)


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
