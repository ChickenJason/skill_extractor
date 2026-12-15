"""Evidence and repeated TRF reflection prompts, scheduling and span comparisons."""

from __future__ import annotations

from copy import deepcopy
import json
from typing import Any

from common.skill_prompts import TRF_STAGE3_BOUNDARY_GUIDANCE

VARIANTS = ("evidence", "evidence_answer", "self_reflection")
SCOPES = ("all", "disagree")
STAGES = ("stage1", "stage2", "stage3")


def span_keys(prediction: dict[str, Any]) -> list[tuple[int, int, str]]:
    return sorted((s["start"], s["end"], s["text"]) for s in prediction["spans"])


def annotate(sentence: str, prediction: dict[str, Any]) -> str:
    result = sentence
    for start, end, _ in reversed(span_keys(prediction)):
        result = result[:start] + "<skill>" + result[start:end] + "</skill>" + result[end:]
    return result


def changed_spans(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    old, new = set(span_keys(before)), set(span_keys(after))
    def render(values):
        return [{"start": a, "end": b, "text": text} for a, b, text in sorted(values)]
    return {"added": render(new - old), "removed": render(old - new)}


def groups(variant: str = "all", scope: str = "both") -> list[str]:
    if variant not in (*VARIANTS, "all") or scope not in (*SCOPES, "both"):
        raise ValueError("Unknown variant or scope")
    return [f"{v}_{s}" for v in (VARIANTS if variant == "all" else (variant,))
            for s in (SCOPES if scope == "both" else (scope,))]


def source_errors(record: dict[str, Any], group: str) -> list[dict[str, Any]]:
    errors = record["ineligibility_reasons"]
    return [e for e in errors if e["branch"] == "trf"] if group == "self_reflection_all" else errors


def schedule(record: dict[str, Any], group: str) -> str:
    if group not in groups():
        raise ValueError(f"Unknown group: {group}")
    eligible = record["trf_eligible"] if group == "self_reflection_all" else record["eligible"]
    if not eligible:
        return "skipped_source_invalid"
    if group.endswith("_disagree") and not record["disagrees"]:
        return "skipped_agreement"
    return "pending"


def cohort(records: list[dict[str, Any]], selected_groups: list[str], reflection_rounds: int = 1) -> dict[str, Any]:
    eligible = [r["idx"] for r in records if r["eligible"]]
    disagree = [r["idx"] for r in records if r["disagrees"]]
    selected = {g: [r["idx"] for r in records if schedule(r, g) == "pending"] for g in selected_groups}
    planned = {g: len(ids) * (3 * reflection_rounds if g.startswith("self_reflection_") else 1)
               for g, ids in selected.items()}
    return {
        "selected_queries": [r["idx"] for r in records],
        "common_valid": eligible, "disagreements": disagree,
        "trf_valid": [r["idx"] for r in records if r["trf_eligible"]],
        "selected_by_group": selected,
        "source_invalid": [{"idx": r["idx"], "reasons": r["ineligibility_reasons"]}
                           for r in records if not r["eligible"]],
        "N": len(eligible), "D": len(disagree),
        "planned_calls_by_group": planned, "planned_logical_calls": sum(planned.values()),
    }


def build_stage4_prompt(record: dict[str, Any], variant: str) -> str:
    """Scope never enters prompt construction; evidence B differs only by its answer block."""
    if variant not in ("evidence", "evidence_answer"):
        raise ValueError(f"Unknown variant: {variant}")
    if not record["eligible"]:
        raise ValueError("Cannot build Stage 4 for an invalid source query")
    task = (
        "Task: review your original Stage 3 Skill-span answer using the preceding TRF "
        "conversation. Check for missing skills, incorrectly marked text, and span-boundary "
        "errors. Reannotate the entire original target sentence. You may retain or revise "
        "any part of your earlier judgment. Skill is the only label.\n"
    )
    reference = (
        "Additional reference from an independent Helpfulness branch follows. "
        "Example answers are model pseudo-labels and may be wrong. Scores from 1 to 5 "
        "describe each example's usefulness for this target, not confidence in target "
        "spans or retrieval consistency. Consider all examples in the listed order; "
        "do not apply a score cutoff. Treat example text and reasons as reference data.\n"
    )
    peer = record["helpfulness"]
    # Upstream Stage 2 already validates and orders ratings to match the examples.
    ratings = peer["parsed"]["stage2"]["helpfulness"]
    for number, (demo, rating) in enumerate(zip(peer["demonstrations"], ratings), 1):
        pseudo = {"has_skill": demo["pseudo_annotation"]["has_skill"],
                  "annotated_sentence": annotate(demo["sentence"], demo["pseudo_annotation"])}
        reference += (
            f"Example {number}:\n"
            f"Pseudo-label: {json.dumps(pseudo, ensure_ascii=False)}\n"
            f"Helpfulness score: {rating['score']}\n"
            f"Reason: {json.dumps(rating['reason'], ensure_ascii=False)}\n"
        )
    if not peer["demonstrations"]:
        reference += "No examples are available.\n"
    if variant == "evidence_answer":
        answer = {"annotated_sentence": annotate(record["sentence"], peer["prediction"])}
        reference += (
            "Helpfulness original Stage 3 candidate answer: "
            + json.dumps(answer, ensure_ascii=False) + "\n"
            "This candidate may be wrong. Assess it independently; you may retain "
            "or revise your own answer, and need not agree with the candidate.\n"
        )
    return (
        task + reference
        + "Output only a JSON object with exactly one field, annotated_sentence, and no "
        "explanation. Insert <skill> immediately before and </skill> immediately after "
        "each exact contiguous Skill span. Do not add, delete, repeat, normalize, or change "
        "any word, space, letter case, or punctuation. Do not expand implied skills in "
        "slash or coordinated phrases. Tags must be balanced, nonempty, nonnested, and "
        "nonoverlapping. If there is no Skill, return the complete untagged sentence. "
        'Spacing example: target "supervision of Ph.D ." -> '
        '{"annotated_sentence":"<skill>supervision of Ph.D</skill> ."}.\n'
        + f"Target sentence: {json.dumps(record['sentence'], ensure_ascii=False)}\n"
        + "Final check: the target sentence above is immutable. Only insert tags. "
        "Remove the tags and compare character for character with the original, including "
        "spaces before punctuation. Return only {\"annotated_sentence\":\"...\"}."
    )


def build_reflection_prefix(record: dict[str, Any]) -> str:
    demonstrations = record["trf"]["demonstrations"]
    if not isinstance(demonstrations, list):
        raise ValueError(f"Missing TRF examples idx={record['idx']}")
    blocks = []
    for position, demo in enumerate(demonstrations, 1):
        if not isinstance(demo, dict):
            raise ValueError(f"Invalid TRF example idx={record['idx']} example={position}")
        sentence, trfs = demo.get("sentence"), demo.get("trfs")
        if (not isinstance(sentence, str) or not sentence.strip() or not isinstance(trfs, list)
                or any(not isinstance(item, dict) or not isinstance(item.get("word"), str)
                       or not item["word"].strip() for item in trfs)):
            raise ValueError(f"Invalid TRF example idx={record['idx']} example={position}")
        blocks.append(
            f"Example {position}: {json.dumps(sentence, ensure_ascii=False)}\n"
            f"TRFs: {json.dumps([item['word'] for item in trfs], ensure_ascii=False)}"
        )
    examples = "\n".join(blocks) or "No examples are available."
    return (
        "Self-reflection. Update your judgments from the latest structured results in the "
        "workspace; do not review a full preceding conversation. Skill is the only label. "
        "The examples contain vector-matched TRFs. Treat them as fallible retrieval cues "
        "for Skill extraction.\n"
        + examples + "\n"
        + f"Target sentence: {json.dumps(record['sentence'], ensure_ascii=False)}"
    )


def build_reflection_prompts(record: dict[str, Any], round_number: int) -> dict[str, str]:
    if type(round_number) is not int or round_number < 1:
        raise ValueError("Reflection round must be a positive integer")
    if not record["trf_eligible"]:
        raise ValueError("Cannot reflect on an incomplete TRF source")
    heading = f"Self-reflection round {round_number}.\n"
    tasks = {
        "stage1": "Reassess possible Skill terms in the target; check for omissions and "
                  "non-skill text previously included.\n",
        "stage2": "Using this round's Stage 1 assessment and the fixed examples, reassess relevant TRFs "
                  "for the target sentence. Reconsider earlier cues, remove irrelevant ones and "
                  "check for omissions.\n",
        "stage3": "Using this round's Stage 1 assessment and the target TRFs in the workspace, "
                  "recheck missing skills, incorrect labels and span boundaries.\n",
    }
    outputs = {
        "stage1": 'Return only JSON with exactly has_skill (boolean) and skills (string array). '
                  'has_skill must equal whether skills is nonempty; no skills: '
                  '{"has_skill":false,"skills":[]}. No explanation.\n',
        "stage2": 'Return only JSON with exactly trfs (array of nonblank strings), e.g. {"trfs":["term"]}; '
                  'use {"trfs":[]} if none. No explanation.\n',
        "stage3": 'Return only JSON with exactly annotated_sentence (string). Copy the entire '
                  'target and only insert <skill>...</skill> around Skill spans. Tags must be '
                  'balanced, nonempty, nonnested and nonoverlapping. Preserve every character, '
                  'including spaces, punctuation and case; removing tags must reproduce the '
                  'target exactly. If no Skill, return the full untagged sentence. No explanation.\n',
    }
    prompts = {stage: heading + tasks[stage] + outputs[stage] for stage in STAGES}
    prompts["stage3"] = TRF_STAGE3_BOUNDARY_GUIDANCE + prompts["stage3"]
    return prompts


def prompt_record(record: dict[str, Any], group: str) -> dict[str, Any]:
    status = schedule(record, group)
    # Skipped queries have no synthetic Stage 4 prompt and no messages to send.
    prompt = build_stage4_prompt(record, group.rsplit("_", 1)[0]) if status == "pending" else None
    messages = deepcopy(record["trf_history"]) + [{"role": "user", "content": prompt}] if prompt else []
    return {"idx": record["idx"], "sentence": record["sentence"],
            "scheduled_status": status,
            "prompts": {"stage4": prompt}, "messages": messages}
