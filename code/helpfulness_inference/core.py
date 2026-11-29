"""Helpfulness prompts, offset-safe pseudo labels, and response checks."""

from __future__ import annotations

import json
from typing import Any

from common.skill_prompts import build_skill_terms_stage1_prompt
from common.skill_spans import PARSER_VERSION


PROMPT_VERSION = "skill-helpfulness-three-stage-v7-output-check-target-last"


def _prompt_version(value: str | None) -> str:
    version = value or PROMPT_VERSION
    if version != PROMPT_VERSION:
        raise ValueError(f"Unsupported Helpfulness prompt version: {version}")
    return version


def annotate_example(sentence: str, spans: list[dict[str, Any]]) -> str:
    """Insert tags by character offset so identical words retain distinct positions."""
    annotated = sentence
    for span in reversed(spans):
        annotated = (
            annotated[:span["start"]] + "<skill>" +
            annotated[span["start"]:span["end"]] + "</skill>" +
            annotated[span["end"]:]
        )
    return annotated


def _skill_terms(demo: dict[str, Any]) -> str:
    """Render accepted span texts in source order, including repeated terms."""
    terms = [span["text"] for span in demo["pseudo_annotation"]["spans"]]
    return json.dumps(terms, ensure_ascii=False)


def build_stage3_prompt(
    query: dict[str, Any], evidence: dict[str, Any],
    stage2: dict[str, Any] | None = None,
    *, prompt_version: str | None = None,
) -> str:
    """Render an offline template or the actual prompt from parsed Stage 2 ratings."""
    # Without an explicit version, render the current template. Run entry points
    # have already checked compatibility, so samples need no repeated check.
    if prompt_version is not None:
        _prompt_version(prompt_version)
    demonstrations = evidence["demonstrations"]
    ratings: dict[int, dict[str, Any]] = {}
    if stage2 is not None:
        ratings = {item["example_id"]: item for item in stage2["helpfulness"]}
        if set(ratings) != set(range(1, len(demonstrations) + 1)):
            raise ValueError("Stage 2 ratings do not match the selected examples")
    blocks = []
    for number, demo in enumerate(demonstrations, start=1):
        score = ratings[number]["score"] if stage2 is not None else "<score from Stage 2>"
        reason = ratings[number]["reason"] if stage2 is not None else "<reason from Stage 2>"
        blocks.append(
            f"Example {number} (helpfulness={score}):\n"
            f"Sentence: {json.dumps(demo['sentence'], ensure_ascii=False)}\n"
            f"Pseudo-label: {_skill_terms(demo)}\n"
            f"Reason: {json.dumps(reason, ensure_ascii=False)}"
        )
    examples = "\n".join(blocks) if blocks else "No examples are available."
    sentence = json.dumps(query["sentence"], ensure_ascii=False)
    return (
        "Task: make the final Skill-span judgment for the target sentence. "
        "The Stage 1 Skill-term answer is only a preliminary reference. Reconsider "
        "it in light of the full conversation, the examples, and their helpfulness "
        "scores and reasons; make your own final judgment about which Skill spans, "
        "if any, appear in the original target sentence. The example answers are "
        "model pseudo-labels and may be wrong. Use helpfulness as guidance without "
        "a hard score cutoff. Return only a JSON object with exactly one field, "
        "annotated_sentence, and no explanation. Copy the target sentence character "
        "for character; only insert <skill> immediately before and </skill> "
        "immediately after each Skill span. Do not add, delete, repeat, normalize, "
        "or change any original word, space, letter case, or punctuation mark. "
        "The earlier Skill-term list may include an implied or expanded phrase; "
        "in slash or coordinated phrases, never repeat a shared word to complete "
        "an implied skill. Every tagged span must be exact contiguous text already "
        "present in the target sentence. Tags must be balanced and cannot be empty, "
        "nested, overlapping, or redundant. If there is no Skill, copy the entire "
        "sentence unchanged. "
        'Positive format: {"annotated_sentence":"Use <skill>SQL</skill> ."}. '
        'Negative format: {"annotated_sentence":"No skill here ."}. '
        'Slash example: target "Planning / Project Management skills" -> '
        '{"annotated_sentence":"<skill>Planning</skill> / '
        '<skill>Project Management</skill> skills"}. '
        'Do not output "Planning Management" because that text is absent. '
        'Spacing example: target "supervision of Ph.D ." -> '
        '{"annotated_sentence":"<skill>supervision of Ph.D</skill> ."}.\n'
        f"{examples}\n"
        f"Target sentence: {sentence}\n"
        "Final check: Treat the target sentence above as immutable. Construct "
        "annotated_sentence only by inserting tags into it. Keep every original "
        "character in the same position after removing tags, including spaces "
        "before punctuation. Remove all tags and compare the result with the "
        "target sentence character for character. Return only a JSON object "
        "with exactly one field, annotated_sentence."
    )


def build_prompts(
    query: dict[str, Any], evidence: dict[str, Any], *, prompt_version: str | None = None,
) -> dict[str, Any]:
    _prompt_version(prompt_version)
    stage1 = build_skill_terms_stage1_prompt(query["sentence"])
    mapping = []
    blocks = []
    for number, demo in enumerate(evidence["demonstrations"], start=1):
        mapping.append({"example_id": number, "demo_idx": demo["idx"]})
        blocks.append(
            f"Example {number}:\n"
            f"Sentence: {json.dumps(demo['sentence'], ensure_ascii=False)}\n"
            f"Pseudo-label: {_skill_terms(demo)}"
        )
    examples = "\n".join(blocks) if blocks else "No examples are available."
    example_count = len(mapping)
    output_check = (
        f"Rate example IDs 1 through {example_count} exactly once. "
        "Every item must have exactly these three keys in this order: "
        '{"example_id":1,"score":4,"reason":"One short sentence."}. '
        "score must be an integer from 1 to 5; reason must be one short "
        "sentence of at most 12 words. Put all explanation text inside reason, "
        "never in a key. Check the keys and IDs silently before sending."
        if example_count else
        'There are no examples. Return exactly {"helpfulness":[]}.'
    )
    stage2 = (
        "Assess how helpful each example is for extracting Skill spans from the target sentence. "
        "Use the earlier preliminary Skill-term assessment. The example answers below are model "
        "pseudo-labels and may be wrong. Score each example exactly once from 1 (least helpful) "
        "to 5 (most helpful), and give a short reason. Do not treat retrieval consistency as a "
        "helpfulness score.\n"
        f"{examples}\n"
        "Output check: Return only a JSON object with exactly one key, helpfulness. "
        + output_check
    )
    stage3 = build_stage3_prompt(query, evidence)
    return {"prompts": {"stage1": stage1, "stage2": stage2, "stage3": stage3},
            "example_id_map": mapping}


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


def parse_stage2(content: Any, example_id_map: list[dict[str, int]]) -> dict[str, Any]:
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
        scores[example_id] = item
    if set(scores) != expected:
        raise ValueError(f"stage2 is missing example IDs: {sorted(expected - set(scores))}")
    return {"helpfulness": [scores[item["example_id"]] for item in example_id_map]}
