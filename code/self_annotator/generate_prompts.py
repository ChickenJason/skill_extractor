"""Render the active inline skill-annotation prompt for every source sentence."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from self_annotator.config import load_config  # noqa: E402
from common.io_utils import atomic_write_json, load_json, resolve_project_path  # noqa: E402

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


def main() -> None:
    from self_annotator.ask_qwen import validate_config

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "self_annotator_qwen.json",
    )
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    config_path = resolve_project_path(PROJECT_ROOT, args.config)
    config = load_config(config_path)
    validate_config(config)
    input_path = (
        resolve_project_path(PROJECT_ROOT, args.input)
        if args.input is not None
        else resolve_project_path(PROJECT_ROOT, config["input"])
    )
    prompt_config = config["prompt"]
    prompt_path = resolve_project_path(PROJECT_ROOT, prompt_config["template"])
    records = validate_records(load_json(input_path))
    template = load_prompt_template(prompt_path)

    if args.validate_only:
        print(f"validated {len(records)} records from {input_path}")
        return
    if args.limit is not None:
        if args.limit < 0:
            raise ValueError("--limit must be non-negative")
        records = records[: args.limit]

    if args.output is None:
        raise ValueError("--output is required unless --validate-only is used")
    output_path = resolve_project_path(PROJECT_ROOT, args.output)
    prompts = generate_prompts(records, template)
    if output_path.exists():
        raise FileExistsError(f"Prompt output already exists: {output_path}")
    atomic_write_json(output_path, prompts)
    print(
        f"generated {len(prompts)} prompts from {prompt_path} -> {output_path}"
    )


if __name__ == "__main__":
    main()
