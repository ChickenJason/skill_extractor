"""Freeze the shared review instructions and budget only the additional UTF-8 text."""

import json

from common.io_utils import require
from common.prompt_templates import render_template
from common.reflection_state import validate_task_fields
from common.run_contract import REVISION_MAX_CHANGES, REVISION_MAX_RETURNS


_TASK_SUFFIXES = {
    "stage2": ("Return only JSON with exactly trfs",),
    "stage3": ("Add missed Skills", "Return only JSON with exactly annotated_sentence"),
}
_SUFFIX_LINES = {stage: len(anchors) for stage, anchors in _TASK_SUFFIXES.items()}


def freeze_revision_pack():
    pack = {"version": 1, "common": render_template(__file__, "revision_common"),
            "region_note": render_template(__file__, "revision_region"),
            "suffix_lines": _SUFFIX_LINES.copy()}
    validate_revision_pack(pack)
    return pack


def validate_revision_pack(pack):
    require(isinstance(pack, dict)
            and set(pack) == {"version", "common", "region_note", "suffix_lines"}
            and type(pack["version"]) is int and pack["version"] == 1
            and pack["suffix_lines"] == _SUFFIX_LINES
            and all(type(n) is int for n in pack["suffix_lines"].values()),
            "Missing or incompatible revision prompt pack")
    for name, size in (("common", 2), ("region_note", 1)):
        text = pack[name]
        lines = text.splitlines() if isinstance(text, str) else []
        require(len(lines) == size and "\n".join(lines) == text and all(line.strip() for line in lines),
                f"Invalid revision prompt: {name}")


def validate_task_layout(tasks, *, checked=None, rating_output=None):
    """Check every field, but scan identical text only once per stage and snapshot."""
    validate_task_fields(tasks)
    for stage, anchors in _TASK_SUFFIXES.items():
        text = tasks[stage]
        rating = rating_output if stage == "stage2" else None
        key = (stage, text) if rating is None else (stage, text, rating)
        if checked is not None and key in checked:
            continue
        if rating is not None:
            # Empty and populated Helpfulness tasks have different output contracts.
            anchors = (rating[0],)
        lines = text.splitlines()
        require(len(lines) > len(anchors) and text.endswith("\n")
                and all(line.startswith(anchor)
                        for line, anchor in zip(lines[-len(anchors):], anchors)),
                f"Unexpected revision task layout: {stage}")
        if rating is not None:
            require(all(fragment in lines[-1] for fragment in rating[1:]),
                    "Unexpected Helpfulness rating constraints")
        if checked is not None:
            checked.add(key)


def render_review_focus(pack, changes):
    if not changes:
        return ""
    if any("region" in item for item in changes):
        return pack["region_note"] + "\n" + pack["common"]
    return pack["common"]


def _extra_text(pack, changes):
    if not changes:
        return "", "", 0
    line = "reflection_memory: " + json.dumps(
        {"changes": changes}, ensure_ascii=False, separators=(",", ":"))
    focus = render_review_focus(pack, changes)
    size = len(("\n" + line).encode("utf-8")) + len((focus + "\n").encode("utf-8"))
    return line, focus, size


def _validate_budget(budget):
    require(isinstance(budget, dict) and budget.get("unit") == "utf8_bytes"
            and type(budget.get("limit")) is int and budget["limit"] > 0,
            "Invalid revision budget")


def select_changes(candidates, pack, budget):
    _validate_budget(budget)
    selected, omitted = [], []
    counts = {"max_changes": 0, "max_returns": 0, "budget": 0}
    returns = 0
    line, focus, size = "", "", 0
    for item in candidates:
        is_return = "returned_to_round" in item
        if len(selected) >= REVISION_MAX_CHANGES:
            reason = "max_changes"
        elif is_return and returns >= REVISION_MAX_RETURNS:
            reason = "max_returns"
        else:
            trial = _extra_text(pack, [*selected, item])
            if trial[2] <= budget["limit"]:
                selected.append(item)
                returns += int(is_return)
                line, focus, size = trial
                continue
            reason = "budget"
        counts[reason] += 1
        omitted.append({"change": item, "reason": reason})
    return {"candidate_count": len(candidates), "selected_count": len(selected),
            "selected": selected, "omitted": omitted, "omitted_counts": counts,
            "added_bytes": {"stage2": size, "stage3": size},
            "memory_line": line, "focus": focus}


def render_round(base_tasks, candidates, pack, budget, *, audit=None):
    if not candidates and audit is None:
        _validate_budget(budget)
        return "", base_tasks["stage2"], base_tasks["stage3"]
    selection = select_changes(candidates, pack, budget)
    if audit is not None:
        audit.update(candidates=candidates, **selection)
    if not selection["memory_line"]:
        return "", base_tasks["stage2"], base_tasks["stage3"]

    def insert(stage):
        lines = base_tasks[stage].splitlines(keepends=True)
        lines.insert(-pack["suffix_lines"][stage], selection["focus"] + "\n")
        return "".join(lines)

    return selection["memory_line"], insert("stage2"), insert("stage3")
