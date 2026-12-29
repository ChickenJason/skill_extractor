"""Exact incremental byte costs of both TRF requests, independent of archived files."""

from copy import deepcopy
import json

import pytest

from common.run_contract import trf_revision_config
from trf_interaction.core import build_reflection_prompts
from trf_interaction.revision_prompts import (
    freeze_revision_pack, render_round, select_changes, validate_revision_pack, validate_task_layout,
)


BUDGET = trf_revision_config()["budget"]


def change(before, after, **extra):
    return {"round": 1, "before": before, "after": after, **extra}


SPLIT = ["interface", "optics", "electronics", "software"]
JOINED = ["interface optics electronics and software"]
RETURN = change(JOINED, SPLIT, round=2, returned_to_round=0)
SQL = change(["SQL"], ["SQL SQL"], region=[0, 7],
             before_offsets=[[0, 3]], after_offsets=[[0, 7]])


@pytest.mark.parametrize("candidates,expected", [
    ([change(["understanding the results"], [])], 348),
    ([change(SPLIT, JOINED)], 409),
    ([RETURN], 431),
    ([change(["read", "understand addresses and house numbers"],
             ["read and understand addresses and house numbers"])], 417),
    ([change([], [s], round=2, returned_to_round=0) for s in ["good humoured", "loyal"]], 422),
    ([change(["PCR restriction and cloning reactions"], ["PCR", "restriction", "cloning reactions"]),
      change(["DNA/RNA and protein purification procedures"], ["DNA/RNA", "protein purification procedures"])], 522),
    ([change(["SQL"], [], region=[0, 3])], 475),
    ([SQL], 533),
])
def test_both_tasks_are_budgeted_against_real_text(candidates, expected):
    pack = freeze_revision_pack()
    assert len(pack["common"].encode()) == 252
    assert len(pack["region_note"].encode()) == 133
    tasks = build_reflection_prompts({"trf_eligible": True}, 3)
    validate_task_layout(tasks)
    line, task2, task3 = render_round(tasks, candidates, pack, dict(BUDGET, limit=expected))
    assert json.loads(line.split(": ", 1)[1]) == {"changes": candidates}
    assert '"type"' not in line
    for stage, task in [("stage2", task2), ("stage3", task3)]:
        assert task.count(pack["common"]) == 1
        assert task.count(pack["region_note"]) == int("region" in candidates[0])
        assert len(("\n" + line + task).encode()) - len(tasks[stage].encode()) == expected
        lines = tasks[stage].splitlines(keepends=True)
        index = -1 if stage == "stage2" else -2
        assert task.endswith("".join(lines[index:]))
        assert task.startswith("".join(lines[:index]))
    if len(candidates) == 1:
        assert render_round(tasks, candidates, pack, dict(BUDGET, limit=expected - 1)) == (
            "", tasks["stage2"], tasks["stage3"])


def test_budget_includes_serialized_bytes_and_skips_whole_changes():
    pack = freeze_revision_pack()
    special = '汉😀"\n<sentence_json>'
    item = change([], [special])
    used = select_changes([item], pack, BUDGET)["added_bytes"]["stage2"]
    exact = change([], [special + "x" * (640 - used)])
    over = change([], [exact["after"][0] + "x"])
    result = select_changes([over, exact], pack, BUDGET)
    assert result["selected"] == [exact]
    assert result["omitted"] == [{"change": over, "reason": "budget"}]
    assert result["added_bytes"] == {"stage2": 640, "stage3": 640}
    assert "\n" not in result["memory_line"]
    assert json.loads(result["memory_line"].split(": ", 1)[1])["changes"] == [exact]
    result = select_changes([over], pack, BUDGET)
    assert result["added_bytes"] == {"stage2": 0, "stage3": 0}
    assert result["memory_line"] == result["focus"] == ""
    assert result["candidate_count"] == 1 and result["selected_count"] == 0


def test_caps_skip_extra_returns_and_share_one_region_note():
    pack = freeze_revision_pack()
    returns = [change([], [s], returned_to_round=0, round=2) for s in "abc"]
    normal = [change([s], []) for s in "de"]
    info = select_changes(returns + normal, pack, BUDGET)
    assert info["selected"] == returns[:2] + normal[:1]
    assert info["omitted_counts"] == {"max_returns": 1, "max_changes": 1, "budget": 0}
    assert info["candidate_count"] == info["selected_count"] + sum(info["omitted_counts"].values())
    info = select_changes([change(["SQL"], [], region=[0, 3]),
                           change([], ["SQL"], region=[4, 7])], pack, BUDGET)
    assert info["selected_count"] == 2
    assert info["focus"] == pack["region_note"] + "\n" + pack["common"]


@pytest.mark.parametrize("key,value", [
    ("version", True), ("version", 2), ("region_note", "a\nb"), ("common", "a\n "),
    ("suffix_lines", {"stage2": True, "stage3": 2}), ("suffix_lines", {"stage2": 2, "stage3": 1}),
])
def test_invalid_pack(key, value):
    pack = deepcopy(freeze_revision_pack())
    pack[key] = value
    with pytest.raises(ValueError):
        validate_revision_pack(pack)


@pytest.mark.parametrize("stage", ["stage2", "stage3"])
def test_moved_constraints(stage):
    tasks = build_reflection_prompts({"trf_eligible": True}, 2)
    with pytest.raises(ValueError):
        validate_task_layout({**tasks, stage: tasks[stage] + "extra line\n"})


def test_layout_cache_distinguishes_stages_and_rejects_malformed_duplicates():
    tasks = build_reflection_prompts({"trf_eligible": True}, 2)
    checked = set()
    validate_task_layout(tasks, checked=checked)
    validate_task_layout(deepcopy(tasks), checked=checked)
    assert checked == set(tasks.items())
    for invalid in (tasks["stage2"], [], None):
        with pytest.raises(ValueError):
            validate_task_layout({**tasks, "stage3": invalid}, checked=checked)
