"""Evidence and repeated TRF reflection prompts, scheduling and span comparisons."""

from __future__ import annotations

from copy import deepcopy
import json
from typing import Any

from common.prompt_templates import render_template
from common.run_contract import STAGES as STAGES  # Preserve the public stage order for callers.
from common.skill_prompts import (
    NO_EXAMPLES, TRF_EXAMPLE_GUIDANCE, TRF_REVIEW_GUIDANCE, TRF_ROLES, TRF_STAGE2_SELECTION,
    TRF_STAGE3_BOUNDARY_GUIDANCE, build_reflection_stage1_prompt,
)

VARIANTS = ("evidence", "evidence_answer", "self_reflection")
SCOPES = ("all", "disagree")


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
    blocks = []
    peer = record["helpfulness"]
    # Upstream Stage 2 already validates and orders ratings to match the examples.
    ratings = peer["parsed"]["stage2"]["helpfulness"]
    for number, (demo, rating) in enumerate(zip(peer["demonstrations"], ratings), 1):
        pseudo = {"has_skill": demo["pseudo_annotation"]["has_skill"],
                  "annotated_sentence": annotate(demo["sentence"], demo["pseudo_annotation"])}
        blocks.append(render_template(
            __file__, "stage4_example", number=number,
            pseudo_json=json.dumps(pseudo, ensure_ascii=False), score=rating["score"],
            reason_json=json.dumps(rating["reason"], ensure_ascii=False),
        ))
    if not peer["demonstrations"]:
        blocks.append(NO_EXAMPLES)
    if variant == "evidence_answer":
        answer = {"annotated_sentence": annotate(record["sentence"], peer["prediction"])}
        blocks.append(render_template(
            __file__, "stage4_answer", answer_json=json.dumps(answer, ensure_ascii=False),
        ))
    return render_template(
        __file__, "stage4", trf_roles=TRF_ROLES, review_guidance=TRF_REVIEW_GUIDANCE,
        evidence="\n".join(blocks), sentence_json=json.dumps(record["sentence"], ensure_ascii=False),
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
        blocks.append(render_template(
            __file__, "reflection_example", number=position,
            sentence_json=json.dumps(sentence, ensure_ascii=False),
            trfs_json=json.dumps([item["word"] for item in trfs], ensure_ascii=False),
        ))
    return render_template(
        __file__, "reflection_prefix", example_guidance=TRF_EXAMPLE_GUIDANCE,
        examples="\n".join(blocks) or NO_EXAMPLES,
        sentence_json=json.dumps(record["sentence"], ensure_ascii=False),
    )


def build_reflection_prompts(record: dict[str, Any], round_number: int) -> dict[str, str]:
    if type(round_number) is not int or round_number < 1:
        raise ValueError("Reflection round must be a positive integer")
    if not record["trf_eligible"]:
        raise ValueError("Cannot reflect on an incomplete TRF source")
    return {
        "stage1": build_reflection_stage1_prompt(round_number),
        "stage2": render_template(
            __file__, "reflection_stage2", round_number=round_number, selection=TRF_STAGE2_SELECTION,
        ) + "\n",
        "stage3": render_template(
            __file__, "reflection_stage3", round_number=round_number,
            boundary_guidance=TRF_STAGE3_BOUNDARY_GUIDANCE,
        ) + "\n",
    }


def prompt_record(record: dict[str, Any], group: str) -> dict[str, Any]:
    status = schedule(record, group)
    # Skipped queries have no synthetic Stage 4 prompt and no messages to send.
    prompt = build_stage4_prompt(record, group.rsplit("_", 1)[0]) if status == "pending" else None
    messages = deepcopy(record["trf_history"]) + [{"role": "user", "content": prompt}] if prompt else []
    return {"idx": record["idx"], "sentence": record["sentence"],
            "scheduled_status": status,
            "prompts": {"stage4": prompt}, "messages": messages}
