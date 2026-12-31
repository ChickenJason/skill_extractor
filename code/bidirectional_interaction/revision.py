"""Build and replay bounded, branch-relative reviews of interaction edits."""

import json
from itertools import pairwise

from common import revision_prompts as common_revision_prompts
from common.io_utils import require
from common.prompt_templates import render_template
from common.revision_memory import (
    Annotation,
    annotation_snapshot,
    compare_annotations,
    detect_reversions,
    serialize_change,
)

from bidirectional_interaction import prompts
from bidirectional_interaction.prompts import BRANCHES

WORKSPACES = ("latest", "revision_focus")
BIDIRECTIONAL_REVISION_WINDOW = 2
BIDIRECTIONAL_REVISION_MAX_CHANGES = 6
BIDIRECTIONAL_REVISION_MAX_RETURNS = 4
BIDIRECTIONAL_REVISION_BUDGET_BYTES = 1280
MEMORY_PREFIX = "interaction_memory: "
TASK_SUFFIX_LINES = 9

# The final line contains the JSON-encoded sentence and varies by record.
_TASK_CONTRACT = [
    "Skill is the only label.",
    "Return only a JSON object with exactly one field: annotated_sentence.",
    ("Copy the entire original target sentence and only insert <skill>...</skill> "
     "around exact contiguous Skill spans."),
    ("Preserve all characters, spaces, punctuation and case. Tags must be balanced, "
     "nonempty, nonnested and nonoverlapping."),
    ("Do not expand implied text. If no Skill is present, return the entire original "
     "sentence without tags."),
    "Removing all tags must reproduce the original target sentence exactly.",
    "Do not provide explanations.",
    "",
]


def bidirectional_revision_config() -> dict:
    return {
        "window_rounds": BIDIRECTIONAL_REVISION_WINDOW,
        "max_changes": BIDIRECTIONAL_REVISION_MAX_CHANGES,
        "max_returns": BIDIRECTIONAL_REVISION_MAX_RETURNS,
        "budget": {"unit": "utf8_bytes", "limit": BIDIRECTIONAL_REVISION_BUDGET_BYTES},
    }


def _config(config: dict | None) -> dict:
    """Offline selection can use different positive limits from a frozen run."""
    if config is None:
        return bidirectional_revision_config()
    limits = ("window_rounds", "max_changes", "max_returns")
    require(isinstance(config, dict) and set(config) == {*limits, "budget"}
            and all(type(config[k]) is int and config[k] > 0 for k in limits),
            "Invalid interaction revision limits")
    budget = config["budget"]
    require(isinstance(budget, dict) and set(budget) == {"unit", "limit"}
            and budget["unit"] == "utf8_bytes"
            and type(budget["limit"]) is int and budget["limit"] > 0,
            "Invalid interaction revision budget")
    return config


def validate_bidirectional_revision_config(settings: dict) -> dict:
    require(isinstance(settings, dict) and settings.get("interaction_workspace") == "revision_focus"
            and settings.get("revision_memory") == bidirectional_revision_config(),
            "Incompatible interaction workspace or revision memory configuration")
    # Equality alone accepts integer-valued floats.
    return _config(settings["revision_memory"])


def freeze_bidirectional_revision_pack() -> dict:
    return validate_bidirectional_revision_pack({
        "common": render_template(__file__, "revision_common"),
        "region_note": render_template(common_revision_prompts.__file__, "revision_region"),
        "suffix_lines": TASK_SUFFIX_LINES,
    })


def validate_bidirectional_revision_pack(pack: dict) -> dict:
    require(isinstance(pack, dict) and set(pack) == {"common", "region_note", "suffix_lines"}
            and type(pack["suffix_lines"]) is int and pack["suffix_lines"] == TASK_SUFFIX_LINES,
            "Missing or incompatible interaction revision prompt pack")
    for name, count in (("common", 2), ("region_note", 1)):
        text = pack[name]
        lines = text.splitlines() if isinstance(text, str) else []
        require(len(lines) == count and "\n".join(lines) == text and all(s.strip() for s in lines),
                f"Invalid interaction revision prompt: {name}")
    return pack


def resolve_bidirectional_workspace_settings(args, settings: dict, snapshot: dict) -> str:
    """Freeze the strategy once, storing user-facing text separately from run identity."""
    strategy = "latest" if args.interaction_workspace is None else args.interaction_workspace
    require(strategy in WORKSPACES, "Unknown interaction workspace")
    settings["interaction_workspace"] = strategy
    if strategy == "revision_focus":
        settings["revision_memory"] = bidirectional_revision_config()
        snapshot["revision_prompt_pack"] = freeze_bidirectional_revision_pack()
    return strategy


def check_bidirectional_snapshot(settings: dict, snapshot: dict) -> dict | None:
    """Use the same frozen workspace contract for resume and downstream fusion."""
    strategy = settings.get("interaction_workspace")
    require(strategy in WORKSPACES, "Missing or invalid interaction workspace")
    expected = {"records"}
    pack = None
    if strategy == "revision_focus":
        validate_bidirectional_revision_config(settings)
        expected.add("revision_prompt_pack")
        pack = snapshot.get("revision_prompt_pack") if isinstance(snapshot, dict) else None
        validate_bidirectional_revision_pack(pack)
    else:
        require("revision_memory" not in settings, "Unexpected revision memory")
        require(isinstance(snapshot, dict) and "revision_prompt_pack" not in snapshot,
                "Unexpected revision prompt pack")
    require(isinstance(snapshot, dict) and set(snapshot) == expected,
            "Invalid bidirectional snapshot fields")
    return pack


def validate_bidirectional_workspace_snapshot(args, settings: dict, snapshot: dict) -> dict | None:
    strategy = settings.get("interaction_workspace")
    require(args.interaction_workspace in (None, strategy),
            "Resume interaction_workspace conflicts with frozen configuration")
    return check_bidirectional_snapshot(settings, snapshot)


def bidirectional_revision_preview(manifest: dict, states: list) -> dict:
    settings = manifest["settings"]
    if settings.get("interaction_workspace") != "revision_focus":
        return {}
    details = {
        "interaction_workspace": "revision_focus",
        "revision_memory": settings["revision_memory"],
        "revision_prompt_pack": "input_snapshot.json#revision_prompt_pack",
        "first_interaction_requests": None,
    }
    for state in states:
        if state.record["eligible"] and state.rounds:
            details["first_interaction_requests"] = {
                "idx": state.record["idx"], "round": state.rounds[0]["round"],
                "messages": {b: state.messages(b) for b in BRANCHES},
            }
            return details
    details["interaction_note"] = "No pending interaction requests"
    return details


def validate_interaction_task_layout(task: str) -> None:
    lines = task.splitlines() if isinstance(task, str) else []
    require(len(lines) > TASK_SUFFIX_LINES and not task.endswith(("\n", "\r"))
            and "\n".join(lines) == task and lines[-TASK_SUFFIX_LINES - 1] == ""
            and lines[-TASK_SUFFIX_LINES:-1] == _TASK_CONTRACT
            and lines[-1].startswith('Target sentence: "') and lines[-1].endswith('"'),
            "Unexpected interaction task layout")


def peer_branch(branch: str) -> str:
    require(branch in BRANCHES, "Unknown interaction branch")
    return BRANCHES[1] if branch == BRANCHES[0] else BRANCHES[0]


def build_interaction_history(
    sentence: str, baseline_branches: dict, completed_steps: list[dict], source_round: int,
    *, window_rounds: int = BIDIRECTIONAL_REVISION_WINDOW,
) -> dict[str, tuple[Annotation, ...]]:
    """Read only the visible window of completed QueryState.rounds, including its left edge."""
    require(type(source_round) is int and 0 <= source_round <= len(completed_steps),
            "Invalid or incomplete interaction source round")
    require(type(window_rounds) is int and window_rounds > 0, "Invalid interaction window")
    history = {b: [] for b in BRANCHES}
    for k in range(max(0, source_round - window_rounds), source_round + 1):
        step = completed_steps[k - 1] if k else baseline_branches
        require(isinstance(step, dict) and ("round" not in step
                or (type(step["round"]) is int and step["round"] == k)),
                f"Invalid interaction history round {k}")
        for b in BRANCHES:
            require(isinstance(step.get(b), dict), f"Missing {b} prediction in round {k}")
            history[b].append(annotation_snapshot(k, sentence, step[b].get("prediction")))
    return {b: tuple(history[b]) for b in BRANCHES}


def build_interaction_candidates(
    sentence: str, branch: str, history_by_branch: dict[str, tuple[Annotation, ...]],
) -> list[dict]:
    """Fold edits within each trajectory before merging the two perspectives."""
    def priority(entry):
        actor, change = entry
        return (change.returned_to_round is None, -change.number, actor != "self",
                change.start, change.end)

    edits = []
    for actor, b in (("self", branch), ("peer", peer_branch(branch))):
        window = history_by_branch[b]
        changes = [c for prev, curr in pairwise(window) for c in compare_annotations(prev, curr)]
        if changes:
            edits.extend((actor, c) for c in detect_reversions(window, changes))
    edits.sort(key=priority)
    candidates = []
    for actor, change in edits:
        raw = serialize_change(sentence, change)
        candidates.append({"round": raw.pop("round"), "actor": actor, **raw})
    return candidates


def render_review_focus(pack: dict, changes: list[dict]) -> str:
    return common_revision_prompts.render_review_focus(pack, changes)


def _compact_json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _added_bytes(line: str, focus: str) -> int:
    # Both insertions include a blank line, on opposite sides of the inserted text.
    return len(("\n\n" + line).encode("utf-8")) + len((focus + "\n\n").encode("utf-8"))


def select_interaction_changes(
    candidates: list[dict], pack: dict, *, config: dict | None = None,
) -> dict:
    """Try whole edits in priority order. A later, smaller edit may still fit."""
    cfg = _config(config)
    validate_bidirectional_revision_pack(pack)
    selected, omitted = [], []
    counts = {"max_changes": 0, "max_returns": 0, "budget": 0}
    returns = 0
    line, focus, size = "", "", 0
    for item in candidates:
        is_return = "returned_to_round" in item
        if len(selected) >= cfg["max_changes"]:
            reason = "max_changes"
        elif is_return and returns >= cfg["max_returns"]:
            reason = "max_returns"
        else:
            trial = [*selected, item]
            trial_line = MEMORY_PREFIX + _compact_json({"changes": trial})
            trial_focus = render_review_focus(pack, trial)
            trial_size = _added_bytes(trial_line, trial_focus)
            if trial_size <= cfg["budget"]["limit"]:
                selected = trial
                returns += int(is_return)
                line, focus, size = trial_line, trial_focus, trial_size
                continue
            reason = "budget"
        counts[reason] += 1
        omitted.append({"change": item, "reason": reason})
    return {
        "candidate_count": len(candidates), "selected_count": len(selected),
        "selected": selected, "omitted": omitted, "omitted_counts": counts,
        "added_bytes": size, "memory_line": line, "focus": focus,
    }


def append_workspace_memory(base_workspace: str, memory_line: str) -> str:
    require(isinstance(base_workspace, str) and base_workspace.strip(),
            "Invalid base interaction workspace")
    if not memory_line:
        return base_workspace
    require(isinstance(memory_line, str) and memory_line.startswith(MEMORY_PREFIX)
            and "\n" not in memory_line and "\r" not in memory_line,
            "Invalid interaction memory line")
    return base_workspace + "\n\n" + memory_line


def _checked_range(pair: list, lower: int, upper: int | None) -> tuple[int, int]:
    require(isinstance(pair, list) and len(pair) == 2 and all(type(n) is int for n in pair)
            and lower <= pair[0] < pair[1] and (upper is None or pair[1] <= upper),
            "Invalid interaction memory region or offsets")
    return pair[0], pair[1]


def _validate_change(item: dict, sentence: str | None) -> None:
    required = {"round", "actor", "before", "after"}
    optional = {"returned_to_round", "region", "before_offsets", "after_offsets"}
    require(isinstance(item, dict) and required <= item.keys() <= required | optional
            and type(item["round"]) is int and item["round"] > 0
            and item["actor"] in ("self", "peer"), "Invalid interaction memory change")
    if "returned_to_round" in item:
        previous = item["returned_to_round"]
        require(type(previous) is int and 0 <= previous <= item["round"] - 2,
                "Invalid interaction memory return round")

    before, after = item["before"], item["after"]
    require(isinstance(before, list) and isinstance(after, list) and (before or after)
            and all(isinstance(s, str) and s.strip() for s in before + after),
            "Invalid interaction memory fragments")
    start, end = 0, len(sentence) if sentence is not None else None
    if "region" in item:
        start, end = _checked_range(item["region"], start, end)
    if "before_offsets" not in item and "after_offsets" not in item:
        require(before != after, "Unchanged interaction memory fragments")
        if sentence is not None:
            region = sentence[start:end]
            require(all(s in region for s in before + after),
                    "Interaction memory fragment differs from sentence")
        return

    require("region" in item and "before_offsets" in item and "after_offsets" in item,
            "Incomplete interaction memory offsets")
    for side in ("before", "after"):
        offsets = item[side + "_offsets"]
        require(isinstance(offsets, list) and len(offsets) == len(item[side]),
                "Interaction memory offsets must match fragments")
        cursor = start
        for pair, text in zip(offsets, item[side]):
            a, b = _checked_range(pair, cursor, end)
            require(b - a == len(text) and (sentence is None or sentence[a:b] == text),
                    "Interaction memory offsets differ from sentence")
            cursor = b
    require(before != after or item["before_offsets"] != item["after_offsets"],
            "Unchanged interaction memory offsets")


def extract_workspace_memory(
    workspace: str, *, sentence: str | None = None, config: dict | None = None,
) -> list[dict]:
    """Validate a frozen workspace without replaying either expert's prior rounds."""
    cfg = _config(config)
    lines = workspace.splitlines() if isinstance(workspace, str) else []
    require(lines and workspace.strip() and "\n".join(lines) == workspace
            and not any(line.startswith(MEMORY_PREFIX) for line in lines[:-1]),
            "Invalid frozen interaction workspace")
    if not lines[-1].startswith(MEMORY_PREFIX):
        return []
    require(len(lines) >= 3 and lines[-2] == "" and any(s.strip() for s in lines[:-2]),
            "Invalid interaction memory separator")
    raw = lines[-1][len(MEMORY_PREFIX):]
    payload = json.loads(raw)
    require(isinstance(payload, dict) and set(payload) == {"changes"}
            and _compact_json(payload) == raw,
            "Invalid interaction memory payload")
    changes = payload["changes"]
    require(isinstance(changes, list) and 1 <= len(changes) <= cfg["max_changes"],
            "Invalid interaction memory change count")
    for item in changes:
        _validate_change(item, sentence)
    require(sum("returned_to_round" in item for item in changes) <= cfg["max_returns"],
            "Too many interaction memory returns")
    return changes


def insert_task_focus(base_task: str, focus: str, pack: dict) -> str:
    validate_bidirectional_revision_pack(pack)
    validate_interaction_task_layout(base_task)
    if not focus:
        return base_task
    lines = base_task.splitlines()
    insertion = len(lines) - pack["suffix_lines"]
    lines[insertion:insertion] = [focus, ""]
    return "\n".join(lines)


def render_task_for_workspace(
    base_task: str, workspace: str, pack: dict, *, sentence: str | None = None,
    config: dict | None = None,
) -> str:
    """Recreate only the task focus, using the exact frozen memory line for the budget."""
    validate_bidirectional_revision_pack(pack)
    cfg = _config(config)
    changes = extract_workspace_memory(workspace, sentence=sentence, config=cfg)
    focus = render_review_focus(pack, changes)
    if changes:
        line = workspace.rsplit("\n", 1)[-1]
        require(_added_bytes(line, focus) <= cfg["budget"]["limit"],
                "Frozen interaction memory exceeds revision budget")
    return insert_task_focus(base_task, focus, pack)


def _base_workspaces(sentence, round_number, total_rounds, baseline_branches, completed_steps):
    source = completed_steps[round_number - 2] if round_number > 1 else baseline_branches
    return prompts.build_workspaces(sentence, round_number, total_rounds, source)


def build_revision_workspaces(
    sentence: str, round_number: int, total_rounds: int, baseline_branches: dict,
    completed_steps: list[dict], pack: dict, *, config: dict | None = None,
    audits: dict | None = None,
) -> dict[str, str]:
    """Freeze both views using only the baseline and rounds completed before this pair."""
    validate_bidirectional_revision_pack(pack)
    cfg = _config(config)
    require(type(round_number) is int and type(total_rounds) is int
            and 1 <= round_number <= total_rounds, "Unknown interaction round")
    source_round = round_number - 1
    history = None
    if source_round:
        history = build_interaction_history(
            sentence, baseline_branches, completed_steps, source_round,
            window_rounds=cfg["window_rounds"])
    workspaces = _base_workspaces(
        sentence, round_number, total_rounds, baseline_branches, completed_steps)
    for branch in BRANCHES:
        candidates = build_interaction_candidates(sentence, branch, history) if history else []
        selection = select_interaction_changes(candidates, pack, config=cfg)
        if audits is not None:
            audits[branch] = {"candidates": candidates, **selection}
        workspaces[branch] = append_workspace_memory(workspaces[branch], selection["memory_line"])
    return workspaces


def _message_bytes(messages: list[dict]) -> int:
    return sum(len(m["content"].encode("utf-8")) for m in messages)


def explain_interaction_round(
    record: dict, completed_steps: list[dict], round_number: int, total_rounds: int, pack: dict,
    *, config: dict | None = None,
) -> dict[str, dict]:
    """Audit one synchronous round offline, without consuming that round's answers."""
    require(isinstance(record, dict) and record.get("eligible") is True,
            "Ineligible interaction record")
    sentence, branches = record["sentence"], record["branches"]
    for b in BRANCHES:
        validate_interaction_task_layout(branches[b]["task"])
    audits = {}
    workspaces = build_revision_workspaces(
        sentence, round_number, total_rounds, branches, completed_steps, pack,
        config=config, audits=audits)
    base = _base_workspaces(sentence, round_number, total_rounds, branches, completed_steps)
    for b, workspace in workspaces.items():
        prefix, base_task = branches[b]["prefix"], branches[b]["task"]
        task = render_task_for_workspace(
            base_task, workspace, pack, sentence=sentence, config=config)
        messages = prompts.render_messages(prefix, workspace, task)
        base_messages = prompts.render_messages(prefix, base[b], base_task)
        delta = _message_bytes(messages) - _message_bytes(base_messages)
        require(delta == audits[b]["added_bytes"],
                "Incorrect interaction revision byte count")
        audits[b].update(workspace=workspace, task=task, messages=messages)
    return audits
