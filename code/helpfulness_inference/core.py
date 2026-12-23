"""Helpfulness prompts, offset-safe pseudo labels, and response checks."""

from __future__ import annotations

import json
from typing import Any

from common.prompt_templates import render_template
from common.skill_prompts import NO_EXAMPLES, build_skill_terms_stage1_prompt


MAX_REASON_WORDS = 16


def _skill_terms(demo: dict[str, Any]) -> str:
    """Render accepted span texts in source order, including repeated terms."""
    terms = [span["text"] for span in demo["pseudo_annotation"]["spans"]]
    return json.dumps(terms, ensure_ascii=False)


def build_stage3_prompt(
    query: dict[str, Any], evidence: dict[str, Any] | None = None,
    stage2: dict[str, Any] | None = None,
) -> str:
    """Build a fixed final task. Older callers may still supply evidence and ratings."""
    return render_template(
        __file__, "stage3", format_examples=render_template(__file__, "stage3_example"),
        sentence_json=json.dumps(query["sentence"], ensure_ascii=False),
    )


def saved_stage3_prompt(record: dict[str, Any]) -> str:
    """Use the frozen task unless the snapshot still has legacy rating slots."""
    prompt = record["prompts"]["stage3"]
    if "\nExample 1 (helpfulness=<score from Stage 2>):" in prompt:
        return build_stage3_prompt(record)
    return prompt


def example_id_map(evidence: dict[str, Any]) -> list[dict[str, int]]:
    return [{"example_id": number, "demo_idx": demo["idx"]}
            for number, demo in enumerate(evidence["demonstrations"], start=1)]


def build_prompts(
    query: dict[str, Any], evidence: dict[str, Any],
) -> dict[str, Any]:
    stage1 = build_skill_terms_stage1_prompt(query["sentence"])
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


def parse_stage1(content: Any) -> dict[str, Any]:
    try:
        value = json.loads(content)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"stage1 is not a JSON object: {error}") from error
    if not isinstance(value, dict) or set(value) != {"has_skill", "skills"}:
        raise ValueError("stage1 must have exactly has_skill and skills")
    has_skill, skills = value["has_skill"], value["skills"]
    if (type(has_skill) is not bool or not isinstance(skills, list)
            or any(not isinstance(word, str) or not word.strip() for word in skills)
            or has_skill != bool(skills)):
        raise ValueError("stage1 has inconsistent has_skill or skills")
    return {"has_skill": has_skill, "skills": skills}


def parse_stage2(
    content: Any, example_id_map: list[dict[str, int]], *,
    max_reason_words: int | None = MAX_REASON_WORDS,
) -> dict[str, Any]:
    """Validate every rating. Legacy snapshots had no enforced word limit."""
    try:
        value = json.loads(content)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"stage2 is not a JSON object: {error}") from error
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
        if max_reason_words is not None:
            word_count = len(reason.split())
            if word_count > max_reason_words:
                raise ValueError(
                    f"stage2 example_id={example_id} reason exceeds "
                    f"{max_reason_words} words (got {word_count})"
                )
        scores[example_id] = item
    if set(scores) != expected:
        raise ValueError(f"stage2 is missing example IDs: {sorted(expected - set(scores))}")
    return {"helpfulness": [scores[item["example_id"]] for item in example_id_map]}
