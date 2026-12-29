"""Helpfulness prompts, offset-safe pseudo labels, and response checks."""

from __future__ import annotations

import json
from typing import Any

from common.io_utils import indexed, require, sha256_json
from common.prompt_templates import render_template
from common.initial_assessment import build_initial_prompt
from common.skill_prompts import NO_EXAMPLES


MAX_REASON_WORDS = 16


def _skill_terms(demo: dict[str, Any]) -> str:
    """Render accepted span texts in source order, including repeated terms."""
    terms = [span["text"] for span in demo["pseudo_annotation"]["spans"]]
    return json.dumps(terms, ensure_ascii=False)


def build_stage3_prompt(query: dict[str, Any]) -> str:
    """Build a fixed final task from the target sentence."""
    return render_template(
        __file__, "stage3", format_examples=render_template(__file__, "stage3_example"),
        sentence_json=json.dumps(query["sentence"], ensure_ascii=False),
    )


def validate_reason_limit(record):
    limit = record.get("max_reason_words")
    require(type(limit) is int and limit == MAX_REASON_WORDS, "Invalid max_reason_words")


def validate_frozen_task(record):
    evidence = record.get("retrieval")
    require(isinstance(evidence, dict), "Missing Helpfulness retrieval")
    indexed(evidence.get("demonstrations"), "Helpfulness examples")
    expected = example_id_map(evidence)
    require(sha256_json(record.get("example_id_map")) == sha256_json(expected),
            "Example mapping differs")
    validate_reason_limit(record)
    _, sep, task = record["prompts"]["stage2"].rpartition("\nOutput check: ")
    limit = f"one short sentence of at most {MAX_REASON_WORDS} words"
    require(sep and (limit in task if expected else '{"helpfulness":[]}' in task),
            "Incompatible Stage 2 output check")
    task, sep, _ = record["prompts"]["stage3"].rpartition("\nTarget sentence: ")
    # Examples can legitimately quote text that looks like a rating placeholder.
    instructions = "\n".join(line for line in task.splitlines()
                             if not line.startswith(("Positive format: ", "Negative format: ")))
    require(sep and "annotated_sentence" in instructions
            and all(slot not in instructions for slot in ("<score from Stage 2>", "<reason from Stage 2>")),
            "Incompatible Stage 3 task")


def example_id_map(evidence: dict[str, Any]) -> list[dict[str, int]]:
    return [{"example_id": number, "demo_idx": demo["idx"]}
            for number, demo in enumerate(evidence["demonstrations"], start=1)]


def build_prompts(
    query: dict[str, Any], evidence: dict[str, Any],
) -> dict[str, Any]:
    stage1 = build_initial_prompt(query)
    mapping = example_id_map(evidence)
    blocks = [
        render_template(
            __file__, "stage2_example", number=number,
            sentence_json=json.dumps(demo["sentence"], ensure_ascii=False),
            skills_json=_skill_terms(demo),
        )
        for number, demo in enumerate(evidence["demonstrations"], start=1)
    ]
    output_check = (
        render_template(__file__, "stage2_output", example_count=len(mapping),
                        max_reason_words=MAX_REASON_WORDS)
        if mapping else render_template(__file__, "stage2_output_empty")
    )
    stage2 = render_template(
        __file__, "stage2", examples="\n".join(blocks) or NO_EXAMPLES, output_check=output_check,
    )
    stage3 = build_stage3_prompt(query)
    return {"prompts": {"stage1": stage1, "stage2": stage2, "stage3": stage3},
            "example_id_map": mapping, "max_reason_words": MAX_REASON_WORDS}


def parse_stage2(content: Any, example_id_map: list[dict[str, int]]) -> dict[str, Any]:
    try:
        value = json.loads(content)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"stage2 is not a JSON object: {error}") from error
    return validate_ratings(value, example_id_map)


def validate_ratings(value: Any, example_id_map: list[dict[str, int]]) -> dict[str, Any]:
    """Validate new or saved ratings and return them in demonstration order."""
    if not isinstance(value, dict) or set(value) != {"helpfulness"} or not isinstance(
        value["helpfulness"], list
    ):
        raise ValueError("stage2 must have exactly a helpfulness array")
    expected = {item["example_id"] for item in example_id_map}
    scores: dict[int, dict[str, Any]] = {}
    for item in value["helpfulness"]:
        if not isinstance(item, dict) or set(item) != {"example_id", "score", "reason"}:
            raise ValueError("stage2 helpfulness item has invalid fields")
        example_id, score, reason = item["example_id"], item["score"], item["reason"]
        if type(example_id) is not int or example_id not in expected:
            raise ValueError(f"stage2 has unknown example_id: {example_id!r}")
        if example_id in scores:
            raise ValueError(f"stage2 has duplicate example_id: {example_id}")
        if type(score) is not int or not 1 <= score <= 5:
            raise ValueError(f"stage2 example_id={example_id} score must be an integer 1–5")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"stage2 example_id={example_id} reason must be non-empty")
        word_count = len(reason.split())
        if word_count > MAX_REASON_WORDS:
            raise ValueError(
                f"stage2 example_id={example_id} reason exceeds {MAX_REASON_WORDS} words (got {word_count})"
            )
        scores[example_id] = item
    if set(scores) != expected:
        raise ValueError(f"stage2 is missing example IDs: {sorted(expected - set(scores))}")
    return {"helpfulness": [scores[item["example_id"]] for item in example_id_map]}
