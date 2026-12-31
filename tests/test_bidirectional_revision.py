"""Offline replay and byte-level checks for the two interaction perspectives."""

import json
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
from bidirectional_interaction import checkpoints, prompts, revision, runner, sources, state
from bidirectional_interaction.prompts import BRANCHES
from common import revision_prompts
from common.io_utils import (
    atomic_write_json,
    atomic_write_jsonl,
    load_json,
    read_jsonl,
    sha256_json,
)
from common.prompt_templates import render_template
from common.run_contract import (
    bind_checkpoint,
    checked_checkpoint,
    checkpoint_identity,
    inference_inputs,
)
from fusion_agent import sources as fusion_sources

from tests import test_bidirectional_interaction as interaction
from tests.run_fixtures import publish_results
from tests.test_bidirectional_concurrency import clients_for, reply
from tests.test_bidirectional_interaction import ANSWERS, args, root_of

setup = interaction.setup


@pytest.fixture
def pack():
    return revision.freeze_bidirectional_revision_pack()


def prediction(sentence, fragments):
    spans = []
    for fragment in fragments:
        if isinstance(fragment, str):
            start = sentence.index(fragment)
            end = start + len(fragment)
        else:
            start, end = fragment
        spans.append({"start": start, "end": end, "text": sentence[start:end]})
    return {"has_skill": bool(spans), "spans": spans}


def step(sentence, number, trf=(), helpfulness=()):
    return {"round": number, "trf": {"prediction": prediction(sentence, trf)},
            "helpfulness": {"prediction": prediction(sentence, helpfulness)}}


def record(sentence, trf=(), helpfulness=()):
    baseline = step(sentence, 0, trf, helpfulness)
    branches = {
        b: {**baseline[b], "prefix": [{"role": "user", "content": f"{b} 上下文"}],
            "task": prompts.build_task(b, sentence)}
        for b in BRANCHES
    }
    return {"idx": 5, "sentence": sentence, "eligible": True, "branches": branches}


def change(text="SQL", **fields):
    return {"round": 1, "actor": "self", "before": [], "after": [text], **fields}


def memory_line(items):
    return "interaction_memory: " + json.dumps(
        {"changes": items}, ensure_ascii=False, separators=(",", ":"))


def budget(limit):
    return dict(revision.bidirectional_revision_config(),
                budget={"unit": "utf8_bytes", "limit": limit})


def message_bytes(messages):
    return sum(len(m["content"].encode("utf-8")) for m in messages)


def replay(data, steps, number, pack, *, config=None):
    """Compare each rendered view against the original latest-only prompt builder."""
    audits = revision.explain_interaction_round(data, steps, number, 4, pack, config=config)
    sentence, branches = data["sentence"], data["branches"]
    source = steps[number - 2] if number > 1 else branches
    latest = prompts.build_workspaces(sentence, number, 4, source)
    assert set(audits) == set(BRANCHES)
    for b, audit in audits.items():
        task, prefix = branches[b]["task"], branches[b]["prefix"]
        base = prompts.render_messages(prefix, latest[b], task)
        assert audit["added_bytes"] == message_bytes(audit["messages"]) - message_bytes(base)
        assert audit["messages"] == prompts.render_messages(
            prefix, audit["workspace"], audit["task"])
        assert audit["candidate_count"] == len(audit["candidates"])
        assert audit["selected_count"] == len(audit["selected"])
        omitted = sum(audit["omitted_counts"].values())
        assert audit["selected_count"] + omitted == audit["candidate_count"]
        if audit["selected"]:
            line = memory_line(audit["selected"])
            assert audit["memory_line"] == line
            assert audit["workspace"] == latest[b] + "\n\n" + line
            lines = task.splitlines()
            assert audit["task"] == "\n".join([*lines[:-9], audit["focus"], "", *lines[-9:]])
            assert revision.extract_workspace_memory(
                audit["workspace"], sentence=sentence, config=config) == audit["selected"]
        else:
            assert audit["memory_line"] == audit["focus"] == ""
            assert audit["added_bytes"] == 0 and audit["messages"] == base
            assert audit["workspace"] == latest[b] and audit["task"] == task
        # A pending branch has only the frozen workspace, base task and prompt pack.
        assert revision.render_task_for_workspace(
            task, audit["workspace"], pack, sentence=sentence, config=config) == audit["task"]
    return audits


def test_idx_5_agreement_then_two_folded_reversions(pack):
    sentence = (
        "As a promotor you therefore need to engage people in the streets and inspire them "
        "to support the cause by conveying knowledge about how <ORGANIZATION> works ."
    )
    long = ["engage people", "inspire them to support the cause",
            "conveying knowledge about how <ORGANIZATION> works"]
    short = ["engage people", "inspire", "conveying knowledge"]
    data = record(sentence, long, short)
    steps = [step(sentence, 1, short, short), step(sentence, 2, long, short)]
    original = deepcopy((data, steps))
    second = replay(data, steps, 2, pack)
    third = replay(data, steps, 3, pack)
    for b, actor in (("trf", "self"), ("helpfulness", "peer")):
        for audit, number, old, new in ((second[b], 1, long, short), (third[b], 2, short, long)):
            expected = [
                {"round": number, "actor": actor, "before": [old[i]], "after": [new[i]],
                 **({"returned_to_round": 0} if number == 2 else {})}
                for i in (1, 2)
            ]
            assert audit["candidates"] == audit["selected"] == expected
            assert audit["memory_line"] == memory_line(expected)
            assert "engage people" not in audit["memory_line"]
            assert audit["focus"] == pack["common"]
    assert (data, steps) == original


def test_static_disagreement_and_first_round_are_byte_identical_to_latest(pack):
    sentence = "Use SQL and Python."
    data = record(sentence, ["SQL"], ["Python"])
    steps = [step(sentence, n, ["SQL"], ["Python"]) for n in range(1, 4)]
    for n in range(1, 5):
        for audit in replay(data, steps, n, pack).values():
            assert audit["candidate_count"] == 0
            assert audit["added_bytes"] == 0 and audit["omitted"] == []


def test_edit_expires_after_two_transitions_and_old_inputs_are_not_scanned(pack):
    sentence = "Use SQL."
    data = record(sentence)
    steps = [step(sentence, n, ["SQL"]) for n in range(1, 4)]
    for n in (2, 3):
        for audit in replay(data, steps, n, pack).values():
            assert audit["candidate_count"] == 1 and audit["selected"][0]["round"] == 1
    data["branches"]["trf"]["prediction"] = None  # Round zero is now outside the window.
    for audit in replay(data, steps, 4, pack).values():
        assert audit["candidate_count"] == 0 and audit["added_bytes"] == 0


def test_priority_reversion_recency_actor_then_position():
    sentence = "a b c d e f g"
    steps = [step(sentence, 1, ["f"], ["e", "g"]),
             step(sentence, 2, ["c", "d", "f"], ["a", "b", "e"])]
    history = revision.build_interaction_history(sentence, record(sentence)["branches"], steps, 2)
    assert revision.build_interaction_candidates(sentence, "trf", history) == [
        change(round=2, actor="peer", before=["g"], after=[], returned_to_round=0),
        change("c", round=2), change("d", round=2),
        change("a", round=2, actor="peer"), change("b", round=2, actor="peer"),
        change("f"), change("e", actor="peer"),
    ]


def test_return_cap_allows_ordinary_edits_until_total_cap(pack):
    returns = [change(c, round=2, returned_to_round=0) for c in "abcde"]
    ordinary = [change(c) for c in "fgh"]
    audit = revision.select_interaction_changes(returns + ordinary, pack)
    assert audit["selected"] == returns[:4] + ordinary[:2]
    assert audit["omitted"] == [
        {"change": returns[4], "reason": "max_returns"},
        {"change": ordinary[2], "reason": "max_changes"},
    ]
    assert audit["omitted_counts"] == {"max_returns": 1, "max_changes": 1, "budget": 0}


@pytest.mark.parametrize("sentence", ["SQL", "编码🧰", 'a "quote"', "one\ntwo", '汉😀"\n<skillset>'])
def test_delta_matches_utf8_messages_and_escaped_json(sentence, pack):
    data = record(sentence)
    steps = [step(sentence, 1, [sentence])]
    for audit in replay(data, steps, 2, pack).values():
        assert audit["selected"][0]["after"] == [sentence]
        assert "\n" not in audit["memory_line"]
        expected = "\n\n" + audit["memory_line"] + pack["common"] + "\n\n"
        assert audit["added_bytes"] == len(expected.encode("utf-8")) <= 1280
        target = json.dumps(sentence, ensure_ascii=False)
        assert audit["task"].endswith("Target sentence: " + target)


def test_default_budget_exactly_1280_or_no_memory(pack):
    unit = revision.select_interaction_changes([change("x")], pack)["added_bytes"]
    exact = "x" * (1 + 1280 - unit)
    for extra in ("", "y"):
        sentence = exact + extra
        steps = [step(sentence, 1, [sentence])]
        for audit in replay(record(sentence), steps, 2, pack).values():
            assert audit["added_bytes"] == (0 if extra else 1280)
            assert audit["omitted_counts"]["budget"] == int(bool(extra))


def test_custom_budget_keeps_whole_items_and_continues_after_oversize(pack):
    long, short = change('汉字😀"\n' * 8), change("X")
    size = len(("\n\n" + memory_line([long]) + pack["common"] + "\n\n").encode("utf-8"))
    exact = revision.select_interaction_changes([long], pack, config=budget(size))
    assert exact["selected"] == [long] and exact["added_bytes"] == size
    smaller = revision.select_interaction_changes([long, short], pack, config=budget(size - 1))
    assert smaller["selected"] == [short] and smaller["memory_line"] == memory_line([short])
    assert smaller["omitted"] == [{"change": long, "reason": "budget"}]
    assert smaller["omitted_counts"] == {"max_changes": 0, "max_returns": 0, "budget": 1}


def test_repeated_fragments_share_one_note_and_use_offsets_only_for_ambiguity(pack):
    sentence = "SQL SQL"
    data = record(sentence, [(0, 3)], [(4, 7)])
    steps = [step(sentence, 1, [(4, 7)], [sentence])]
    audits = replay(data, steps, 2, pack)
    items = [
        change(before=["SQL"], after=[], region=[0, 3]), change(region=[4, 7]),
        change(sentence, actor="peer", before=["SQL"], region=[0, 7],
               before_offsets=[[4, 7]], after_offsets=[[0, 7]]),
    ]
    assert audits["trf"]["memory_line"] == memory_line(items)
    for audit in audits.values():
        assert audit["selected_count"] == 3
        assert audit["focus"] == pack["region_note"] + "\n" + pack["common"]
        assert audit["task"].count(pack["region_note"]) == 1
        extra = memory_line(audit["selected"]) + audit["focus"]
        assert audit["added_bytes"] == len(extra.encode("utf-8")) + 4


def test_identical_fragment_at_different_unicode_offsets_is_a_real_edit(pack):
    sentence = "😀aaa"
    data = record(sentence, [(1, 3)])
    steps = [step(sentence, 1, [(2, 4)])]
    audit = replay(data, steps, 2, pack)["trf"]
    assert audit["selected"] == [
        change("aa", before=["aa"], region=[1, 4],
               before_offsets=[[1, 3]], after_offsets=[[2, 4]]),
    ]


def test_frozen_config_and_prompt_bytes(pack):
    assert revision.WORKSPACES == ("latest", "revision_focus")
    cfg = revision.bidirectional_revision_config()
    assert cfg == {
        "window_rounds": 2, "max_changes": 6, "max_returns": 4,
        "budget": {"unit": "utf8_bytes", "limit": 1280},
    }
    settings = {"interaction_workspace": "revision_focus", "revision_memory": cfg}
    assert revision.validate_bidirectional_revision_config(settings) is cfg
    for invalid in (None, {}, dict(settings, interaction_workspace="latest"),
                    dict(settings, revision_memory=budget(1279))):
        with pytest.raises(ValueError):
            revision.validate_bidirectional_revision_config(invalid)
    template = Path(revision.__file__).with_name("prompt_template") / "revision_common.txt"
    assert template.read_bytes() == (
        b"[Revision review]\n"
        b"Review the recorded annotation changes against the original sentence. Annotations and "
        b"changes from either expert may be incorrect. Make an independent judgment from textual "
        b"evidence, regardless of agreement, revision order, or frequency.\n"
    )
    assert pack == {
        "common": template.read_text(encoding="utf-8").rstrip("\n"),
        "region_note": render_template(revision_prompts.__file__, "revision_region"),
        "suffix_lines": 9,
    }
    assert revision.validate_bidirectional_revision_pack(pack) is pack


@pytest.mark.parametrize("field,value", [
    ("window_rounds", 2.0), ("max_changes", 6.0), ("max_returns", 4.0), ("limit", 1280.0),
    ("window_rounds", False), ("max_changes", True), ("max_returns", 0), ("limit", True),
    ("limit", -1), ("unit", "tokens"), ("unknown", 5),
])
def test_config_rejects_wrong_types_units_and_limits_even_without_edits(pack, field, value):
    cfg = revision.bidirectional_revision_config()
    target = cfg["budget"] if field in ("limit", "unit") else cfg
    target[field] = value
    with pytest.raises(ValueError):
        revision.validate_bidirectional_revision_config(
            {"interaction_workspace": "revision_focus", "revision_memory": cfg})
    with pytest.raises(ValueError):
        revision.select_interaction_changes([], pack, config=cfg)


@pytest.mark.parametrize("key,value", [
    ("extra", 1), ("common", "x\n "), ("common", "x\r\ny"), ("common", "x\ny\n"),
    ("region_note", "x\ny"), ("region_note", ""), ("region_note", None),
    ("suffix_lines", 9.0), ("suffix_lines", True), ("suffix_lines", 8),
])
def test_invalid_prompt_pack_even_without_memory(pack, key, value):
    pack[key] = value
    with pytest.raises(ValueError):
        revision.render_task_for_workspace(prompts.build_task("trf", "SQL"), "workspace", pack)


def test_exact_task_contract_and_blank_separator_are_required_for_both_experts(pack):
    data = record("SQL")
    task = data["branches"]["helpfulness"]["task"]
    lines = task.splitlines()
    assert len(lines) == 18 and "\n".join(lines) == task
    assert revision.insert_task_focus(task, "", pack) == task
    bad_tasks = [None, task + "\n", task + "\r", task.replace("\n", "\r\n"),
                 task[:-1], task.replace("Target sentence: ", "Target: "), "\n".join(lines[-9:])]
    for i in range(-10, -1):
        altered = lines.copy()
        altered[i] += " "
        bad_tasks.append("\n".join(altered))
    for bad in bad_tasks:
        with pytest.raises(ValueError, match="layout"):
            revision.render_task_for_workspace(bad, "workspace", pack)
        data["branches"]["helpfulness"]["task"] = bad
        with pytest.raises(ValueError, match="layout"):
            revision.explain_interaction_round(data, [], 1, 3, pack)


def test_source_window_round_numbers_and_eligibility(pack):
    data = record("SQL")
    baseline = data["branches"]
    steps = [step("SQL", 1), step("SQL", 2, ["SQL"])]
    history = revision.build_interaction_history("SQL", baseline, steps, 2, window_rounds=1)
    assert [a.number for a in history["trf"]] == [1, 2]
    assert revision.build_interaction_candidates("SQL", "helpfulness", history) == [
        change(round=2, actor="peer")]
    with pytest.raises(ValueError):
        revision.peer_branch("other")
    for source in (-1, True, 1.0, 3):
        with pytest.raises(ValueError):
            revision.build_interaction_history("SQL", baseline, steps, source)
    for number in (0, True, 5, 4):  # Round 4 is in range, but round 3 isn't complete.
        with pytest.raises(ValueError):
            revision.explain_interaction_round(data, steps, number, 4, pack)
    with pytest.raises(ValueError):
        revision.explain_interaction_round(dict(data, eligible=1), steps, 1, 4, pack)
    for wrong in (True, 2):
        with pytest.raises(ValueError):
            revision.build_interaction_history("SQL", baseline, [dict(steps[0], round=wrong)], 1)


def test_frozen_memory_must_be_unique_final_separated_and_nonempty():
    line = memory_line([change()])
    for bad in (
        "", None, "base\n", "base\r\nbody", "base\n" + line, "base\n\n" + line + "\n\n" + line,
        "base\n\n" + line + "\nend", "base\n\n" + memory_line([]),
        "base\n\ninteraction_memory: broken", 'base\n\ninteraction_memory: {"changes":null}',
        'base\n\ninteraction_memory: {"changes":[],"extra":[]}', "base\n\ninteraction_memory: []",
    ):
        with pytest.raises(ValueError):
            revision.extract_workspace_memory(bad)
    assert revision.extract_workspace_memory("base") == []
    assert revision.append_workspace_memory("base", "") == "base"
    for bad in ("other: {}", line + "\r", line + "\n"):
        with pytest.raises(ValueError):
            revision.append_workspace_memory("base", bad)
    with pytest.raises(ValueError):
        revision.append_workspace_memory(" ", line)


@pytest.mark.parametrize("item", [
    None, {}, change(extra=True), change(actor="trf"), change(round=True), change(round=False),
    change(round=1.0), change(round=0), change(returned_to_round=0),
    change(round=2, returned_to_round=False), change(round=3, returned_to_round=True),
    change(round=2, returned_to_round=1), change(round=2, returned_to_round=-1),
    change(before=["SQL"]), change(after=[]), change(after=[""]), change(after=[42]),
    change(before="SQL"), change(after="SQL"), change(region=[False, 3]), change(region=[0, True]),
    change(region=[-1, 3]), change(region=[0, 8]), change(region=[3, 3]), change(region=[0]),
    change(region=[0, 3], after_offsets=[[0, 3]]),
    change(before_offsets=[], after_offsets=[[0, 3]]),
])
def test_bad_frozen_change_schema(item):
    with pytest.raises(ValueError):
        revision.extract_workspace_memory("base\n\n" + memory_line([item]), sentence="SQL SQL")


@pytest.mark.parametrize("edits", [
    {"before_offsets": [[False, 3]]}, {"before_offsets": [[0, True]]},
    {"after_offsets": [[0.0, 7]]}, {"after_offsets": [[0, 8]]},
    {"before_offsets": [[1, 4]]}, {"before_offsets": []}, {"after_offsets": None},
    {"before": ["SXL"]}, {"region": [1, 7]}, {"after": ["SQL"], "after_offsets": [[0, 3]]},
])
def test_frozen_offsets_match_their_fragment_and_region(edits):
    item = change("SQL SQL", before=["SQL"], region=[0, 7],
                  before_offsets=[[0, 3]], after_offsets=[[0, 7]])
    item.update(edits)
    with pytest.raises(ValueError):
        revision.extract_workspace_memory("base\n\n" + memory_line([item]), sentence="SQL SQL")


def test_frozen_count_caps_and_budget_include_both_blank_lines_and_region_note(pack):
    for items in ([change()] * 7, [change(round=2, returned_to_round=0)] * 5):
        with pytest.raises(ValueError):
            revision.extract_workspace_memory("base\n\n" + memory_line(items))
    task = prompts.build_task("trf", "SQL SQL")
    line = memory_line([change(region=[0, 3])])
    workspace = "base\n\n" + line
    focus = pack["region_note"] + "\n" + pack["common"]
    size = len(("\n\n" + line + focus + "\n\n").encode("utf-8"))
    assert revision.render_task_for_workspace(
        task, workspace, pack, sentence="SQL SQL", config=budget(size)
    ) == revision.insert_task_focus(task, focus, pack)
    with pytest.raises(ValueError, match="budget"):
        revision.render_task_for_workspace(
            task, workspace, pack, sentence="SQL SQL", config=budget(size - 1))
    with pytest.raises(ValueError, match="budget"):
        revision.render_task_for_workspace(
            task, "base\n\n" + memory_line([change("汉" * 400)]), pack)


def revision_args(roots, rounds=3, *options):
    return args(roots, "--interaction-workspace", "revision_focus",
                "--interaction-rounds", str(rounds), *options)


def unexpected_call(*args, **kwargs):
    pytest.fail("Unexpected rendering, request or publication during recovery")


@pytest.mark.parametrize("rounds", [3, 4])
def test_runner_replays_each_view_and_publishes_complete_rounds(setup, pack, rounds):
    roots, clients, factory, _ = setup
    # R0 is SQL vs Python. TRF either returns to SQL at R2 or stays with Python.
    for b in BRANCHES:
        for n in range(1, rounds + 1):
            flip_back = b == "trf" and rounds == 3 and n >= 2
            clients[b].actions[n] = {
                "content": ANSWERS[0 if flip_back else 1],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }
    result = runner.run(revision_args(roots, rounds), client_factory=factory)
    assert result["status"] == "completed" and "first_interaction_requests" not in result
    root = root_of(result)
    manifest = load_json(root / "manifest.json")
    settings = manifest["settings"]
    assert settings["interaction_workspace"] == "revision_focus"
    assert settings["revision_memory"] == revision.bidirectional_revision_config()
    assert manifest["config_sha256"] == checkpoint_identity(manifest)
    snapshot = load_json(root / "input_snapshot.json")
    assert revision.check_bidirectional_snapshot(settings, snapshot) == pack
    assert manifest["input_sha256"] == sources.input_digest(snapshot["records"])
    data, = snapshot["records"]
    checkpoint, = read_jsonl(root / "checkpoints.jsonl")
    checked_checkpoint(checkpoint, manifest["config_sha256"])
    assert set(checkpoint) == {"idx", "rounds"}
    steps = checkpoint["rounds"]
    assert len(steps) == rounds
    initial = prompts.build_workspaces(data["sentence"], 1, rounds, data["branches"])
    for b, actor in (("trf", "self"), ("helpfulness", "peer")):
        source = data["branches"][b]
        requests = clients[b].messages
        assert len(requests) == rounds
        assert requests[0] == prompts.render_messages(source["prefix"], initial[b], source["task"])
        edits = [change(actor=actor, before=["SQL"], after=[]), change("Python", actor=actor)]
        assert requests[1][-2]["content"].endswith("\n\n" + memory_line(edits))
        assert "[Revision review]" in requests[1][-1]["content"]
        if rounds == 3:
            returns = [
                change(round=2, actor=actor, returned_to_round=0),
                change(round=2, actor=actor, before=["Python"], after=[], returned_to_round=0),
            ]
            assert requests[2][-2]["content"].endswith("\n\n" + memory_line(returns))
        else:
            assert requests[2][-2]["content"].endswith("\n\n" + memory_line(edits))
            assert revision.MEMORY_PREFIX not in requests[3][-2]["content"]
            assert requests[3][-1]["content"] == source["task"]
        assert read_jsonl(root / b / "predictions.jsonl") == [
            {"idx": 1, "sentence": data["sentence"], "prediction": steps[-1][b]["prediction"]}]
    rows = read_jsonl(root / "rounds.jsonl")
    assert len(rows) == rounds
    for n, (saved, row) in enumerate(zip(steps, rows, strict=True), 1):
        assert set(saved) == {"round", "source_round", *BRANCHES}
        assert row == {"idx": 1, "round": n, "agrees": n == 1 or rounds == 4,
                       **{f"{b}_prediction": saved[b]["prediction"] for b in BRANCHES}}
        audits = revision.explain_interaction_round(data, steps, n, rounds, pack)
        for b in BRANCHES:
            assert set(saved[b]) == {
                "workspace", "status", "content", "prediction", "error", "usage_attempts"}
            assert saved[b]["workspace"] == audits[b]["workspace"]
            assert clients[b].messages[n - 1] == audits[b]["messages"]
    status, = read_jsonl(root / "statuses.jsonl")
    assert status["status"] == "complete" and status["completed_rounds"] == rounds
    usage = read_jsonl(root / "usage.jsonl")
    assert [(u["round"], u["branch"], u["attempt"]) for u in usage] == [
        (n, b, 1) for n in range(1, rounds + 1) for b in BRANCHES]
    assert manifest["usage_summary"]["overall"]["total_tokens"] == 24 * rounds
    assert not (root / checkpoints.UPDATES).exists()


class LatestOnly(list):
    def __iter__(self):
        pytest.fail("QueryState scanned historical rounds during restore or preflight")

    def __getitem__(self, index):
        assert index == -1
        return super().__getitem__(index)


def restore_latest_only(root):
    manifest = load_json(root / "manifest.json")
    snapshot = load_json(root / "input_snapshot.json")
    identity = manifest["config_sha256"]
    checkpoint, = read_jsonl(root / "checkpoints.jsonl")
    checked_checkpoint(checkpoint, identity)
    checkpoint["rounds"] = LatestOnly(checkpoint["rounds"])
    restored = state.QueryState(
        snapshot["records"][0], manifest["settings"]["interaction_rounds"], checkpoint,
        identity=identity, workspace_strategy="revision_focus",
        revision_pack=snapshot["revision_prompt_pack"],
        revision_config=manifest["settings"]["revision_memory"])
    restored.preflight()
    return restored


@pytest.mark.parametrize("failed", BRANCHES)
def test_resume_retries_only_frozen_request_then_skips_completed_state(setup, monkeypatch, failed):
    roots, clients, factory, calls = setup
    clients["trf"].actions[1] = ANSWERS[1]
    clients[failed].actions[2] = RuntimeError("temporary failure")
    root = root_of(runner.run(revision_args(roots), client_factory=factory))
    original = clients[failed].messages[1]
    assert revision.MEMORY_PREFIX in original[-2]["content"]
    assert "[Revision review]" in original[-1]["content"]
    pending = restore_latest_only(root)
    assert pending.status == "request_error" and pending.messages(failed) == original
    for b in BRANCHES:
        clients[b] = interaction.Client(b)
    monkeypatch.setattr(revision, "freeze_bidirectional_revision_pack", unexpected_call)
    builder = state.build_revision_workspaces
    with patch.object(state, "build_revision_workspaces", wraps=builder) as build:
        result = runner.run(args(None, "--resume"), client_factory=factory)
    assert result["status"] == "completed"
    assert [call.args[1] for call in build.call_args_list] == [3]
    assert clients[failed].messages[0] == original and len(clients[failed].messages) == 2
    peer_requests = clients[revision.peer_branch(failed)].messages
    assert len(peer_requests) == 1 and "round: 3 of 3" in peer_requests[0][-2]["content"]
    assert len(read_jsonl(root / "usage.jsonl")) == 7
    assert len(read_jsonl(root / "rounds.jsonl")) == 3
    calls.clear()
    for module, name in ((runner, "require_credentials"), (state, "render_messages"),
                         (state, "render_task_for_workspace"), (state, "build_revision_workspaces"),
                         (state, "validate_interaction_task_layout"), (sources, "build_task")):
        monkeypatch.setattr(module, name, unexpected_call)
    assert restore_latest_only(root).status_record()["status"] == "complete"
    assert runner.run(args(None, "--resume"), client_factory=factory)["status"] == "completed"
    assert not calls and len(read_jsonl(root / "usage.jsonl")) == 7


def assert_resume_rejected(root, monkeypatch, match, *options):
    def files():
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()}

    before = files()
    monkeypatch.setattr(runner, "require_credentials", unexpected_call)
    monkeypatch.setattr(runner, "_write_outputs", unexpected_call)
    with pytest.raises(ValueError, match=match):
        runner.run(args(None, "--resume", *options), client_factory=unexpected_call)
    assert files() == before


@pytest.mark.parametrize("stop_after", ["workspaces", "result", "tamper"])
def test_resume_after_durable_round_two_log_entry(setup, monkeypatch, stop_after):
    roots, clients, factory, _ = setup
    clients["trf"].actions[1] = ANSWERS[1]
    append = checkpoints.append_jsonl

    def crash(path, update):
        append(path, update)
        target = "result" if stop_after == "result" else "workspaces"
        if update["round"] == 2 and target in update:
            raise OSError("crash after sync")

    with monkeypatch.context() as mp:
        mp.setattr(checkpoints, "append_jsonl", crash)
        with pytest.raises(OSError, match="after sync"):
            runner.run(revision_args(roots, 2), client_factory=factory)
    root = runner.PROJECT_ROOT / "output/bidirectional_interaction/experiment"
    path = root / checkpoints.UPDATES
    events = read_jsonl(path)
    assert len(read_jsonl(root / "checkpoints.jsonl")[0]["rounds"]) == 1
    pair = events[2]
    assert set(pair) == {"idx", "round", "workspaces", "checkpoint_sha256"}
    assert all(revision.MEMORY_PREFIX in view for view in pair["workspaces"].values())
    if stop_after == "tamper":
        identity = load_json(root / "manifest.json")["config_sha256"]
        checked_checkpoint(pair, identity)
        pair["workspaces"]["helpfulness"] += "\n\n" + memory_line([])
        events[2] = bind_checkpoint(pair, identity)
        atomic_write_jsonl(path, events)
        assert_resume_rejected(root, monkeypatch, "Invalid checkpoint_updates.jsonl.*workspace")
        return
    for b in BRANCHES:
        clients[b] = interaction.Client(b)
    monkeypatch.setattr(state, "build_revision_workspaces", unexpected_call)
    assert runner.run(args(None, "--resume"), client_factory=factory)["status"] == "completed"
    assert not path.exists() and len(read_jsonl(root / "usage.jsonl")) == 4
    for b in BRANCHES:
        if stop_after == "result" and b == events[-1]["branch"]:
            assert not clients[b].messages
        else:
            request, = clients[b].messages
            assert request[-2]["content"] == pair["workspaces"][b]
            assert "[Revision review]" in request[-1]["content"]


@pytest.mark.parametrize("strategy,fault,match", [
    ("latest", "conflict", "conflict"),
    ("revision_focus", "conflict", "conflict"),
    ("latest", "missing_workspace", "interaction workspace"),
    ("latest", "unknown_workspace", "interaction workspace"),
    ("latest", "extra_config", "revision_memory"),
    ("latest", "extra_pack", "Unexpected revision prompt pack"),
    ("revision_focus", "missing_config", "revision memory configuration"),
    ("revision_focus", "float_limit", "revision budget"),
    ("revision_focus", "missing_pack", "revision prompt pack"),
    ("revision_focus", "task", "interaction task layout"),
    ("revision_focus", "memory", "interaction memory change count"),
])
def test_pending_resume_rejects_damage_before_writes(setup, monkeypatch, strategy, fault, match):
    roots, clients, factory, _ = setup
    clients["trf"].actions[1] = ANSWERS[1]
    clients["helpfulness"].actions[2] = RuntimeError("pause")
    cli = args(roots, "--interaction-rounds", "3", "--interaction-workspace", strategy)
    root = root_of(runner.run(cli, client_factory=factory))
    manifest = load_json(root / "manifest.json")
    settings = manifest["settings"]
    options = []
    if fault == "conflict":
        other = "latest" if strategy == "revision_focus" else "revision_focus"
        options = ["--interaction-workspace", other]
    elif fault in ("extra_pack", "missing_pack", "task"):
        path = root / "input_snapshot.json"
        frozen = load_json(path)
        if fault == "extra_pack":
            frozen["revision_prompt_pack"] = revision.freeze_bidirectional_revision_pack()
        elif fault == "missing_pack":
            del frozen["revision_prompt_pack"]
        else:
            # The completed peer's base task is also needed for a subsequent round.
            frozen["records"][0]["branches"]["trf"]["task"] += "\n"
        assert sources.input_digest(frozen["records"]) == manifest["input_sha256"]
        atomic_write_json(path, frozen)
    elif fault == "memory":
        path = root / "checkpoints.jsonl"
        row, = read_jsonl(path)
        checked_checkpoint(row, manifest["config_sha256"])
        slot = row["rounds"][-1]["helpfulness"]
        assert revision.MEMORY_PREFIX in slot["workspace"]
        slot["workspace"] = slot["workspace"].rsplit("\n", 1)[0] + "\n" + memory_line([])
        atomic_write_jsonl(path, [bind_checkpoint(row, manifest["config_sha256"])])
    else:
        if fault == "missing_workspace":
            del settings["interaction_workspace"]
        elif fault == "unknown_workspace":
            settings["interaction_workspace"] = "other"
        elif fault == "extra_config":
            settings["revision_memory"] = revision.bidirectional_revision_config()
        elif fault == "missing_config":
            del settings["revision_memory"]
        else:
            settings["revision_memory"]["budget"]["limit"] = 1280.0
        manifest["config_sha256"] = checkpoint_identity(manifest)
        atomic_write_json(root / "manifest.json", manifest)
    assert_resume_rejected(root, monkeypatch, match, *options)


@pytest.mark.parametrize("preview", [True, False])
def test_new_run_preflights_tasks_before_creating_directory(setup, monkeypatch, preview):
    roots, *_ = setup
    monkeypatch.setattr(sources, "build_task", lambda *_: "broken task")
    monkeypatch.setattr(runner, "require_credentials", unexpected_call)
    with pytest.raises(ValueError, match="interaction task layout"):
        runner.run(revision_args(roots), preview=preview, client_factory=unexpected_call)
    assert not (runner.PROJECT_ROOT / "output").exists()


def test_state_requires_exact_workspace_inputs(pack):
    data = record("SQL")
    config = revision.bidirectional_revision_config()
    for strategy, prompts_pack, cfg in (
        ("unknown", None, None), ("latest", pack, None), ("latest", None, config),
        ("revision_focus", None, config), ("revision_focus", pack, None),
        ("revision_focus", pack, budget(1279)),
    ):
        with pytest.raises(ValueError):
            state.QueryState(data, 2, identity="test", workspace_strategy=strategy,
                             revision_pack=prompts_pack, revision_config=cfg)


def test_revision_concurrency_matches_serial_byte_for_byte(setup, monkeypatch, tmp_path):
    roots, *_ = setup
    interaction.make_sources(roots["trf"].parent, count=4)

    def numbered(content, idx):
        answer = json.loads(content)
        answer["annotated_sentence"] += f" Example {idx}."
        return json.dumps(answer)

    # Give each source row distinct text while keeping the original SQL/Python offsets.
    for root in roots.values():
        for name in ("predictions.jsonl", "process.jsonl"):
            rows = read_jsonl(root / name)
            for row in rows:
                if name == "predictions.jsonl":
                    row["sentence"] += f" Example {row['idx']}."
                else:
                    response = row["responses"]["stage3"]
                    response["content"] = numbered(response["content"], row["idx"])
            atomic_write_jsonl(root / name, rows)
        prompts_path = root / "prompts/records.json"
        records = load_json(prompts_path)
        for row in records:
            row["sentence"] += f" Example {row['idx']}."
        atomic_write_json(prompts_path, records)
        manifest = load_json(root / "manifest.json")
        manifest["input_sha256"] = sha256_json(inference_inputs(records))
        atomic_write_json(root / "manifest.json", manifest)
        publish_results(root)

    def respond(key, messages):
        result = reply(key)
        result["content"] = numbered(result["content"], key[0])
        return result

    outputs = []
    for workers in (1, 4):
        # Same run ID and absolute sources also bind identical checkpoint digests.
        monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path / str(workers))
        result = runner.run(revision_args(roots, 4, "--workers", str(workers)),
                            client_factory=clients_for(respond, []))
        assert result["statuses"] == {"complete": 4}
        root = root_of(result)
        manifest = load_json(root / "manifest.json")
        assert manifest["performance"]["workers"] == workers
        assert manifest["usage_summary"]["overall"]["calls"] == 32
        assert revision.MEMORY_PREFIX in (root / "checkpoints.jsonl").read_text(encoding="utf-8")
        outputs.append((manifest["usage_summary"], {
            name: (root / name).read_bytes()
            for name in ("checkpoints.jsonl", "rounds.jsonl", "statuses.jsonl", "usage.jsonl",
                         "trf/predictions.jsonl", "helpfulness/predictions.jsonl")
        }))
    assert outputs[0] == outputs[1]


def test_revision_preview_uses_frozen_first_pair_and_keeps_latest_summary(setup, monkeypatch):
    roots, _, _, calls = setup
    monkeypatch.setattr(runner, "require_credentials", unexpected_call)
    assert args(roots).interaction_workspace is None
    with pytest.raises(SystemExit):
        args(roots, "--interaction-workspace", "other")
    latest = runner.run(args(roots, "--interaction-rounds", "3"), preview=True)
    assert set(latest) == {"preview_root", "status", "interaction_rounds", "statuses",
                           "planned_logical_calls", "has_errors"}
    old = load_json(root_of(latest) / "manifest.json")
    assert old["settings"]["interaction_workspace"] == "latest"
    assert "revision_memory" not in old["settings"]
    focus = runner.run(revision_args(roots, 3, "--run-id", "focus"), preview=True)
    root = root_of(focus)
    assert root == runner.PROJECT_ROOT / "output/bidirectional_interaction/.previews/focus"
    assert focus["interaction_workspace"] == "revision_focus"
    assert focus["revision_memory"] == revision.bidirectional_revision_config()
    assert focus["revision_prompt_pack"] == "input_snapshot.json#revision_prompt_pack"
    assert load_json(root / "manifest.json")["input_sha256"] == old["input_sha256"]
    frozen = load_json(root_of(latest) / "input_snapshot.json")
    first = read_jsonl(root_of(latest) / "checkpoints.jsonl")[0]["rounds"][0]
    branches = frozen["records"][0]["branches"]
    assert focus["first_interaction_requests"] == {
        "idx": 1, "round": 1,
        "messages": {b: prompts.render_messages(
            branches[b]["prefix"], first[b]["workspace"], branches[b]["task"]) for b in BRANCHES},
    }
    interaction.change_rows(roots["trf"] / "statuses.jsonl",
                            lambda rows: rows[0].update(status="format_error"))
    skipped = runner.run(revision_args(roots, 3, "--run-id", "skipped"), preview=True)
    assert skipped["first_interaction_requests"] is None
    assert skipped["interaction_note"] == "No pending interaction requests"
    assert not calls and (root / "usage.jsonl").read_bytes() == b""


def test_powershell_forwards_valid_workspace_and_rejects_invalid(tmp_path):
    executable = shutil.which("pwsh") or shutil.which("powershell")
    if not executable:
        pytest.skip("PowerShell is unavailable")
    script = Path("scripts/bidirectional_interaction/run.ps1")
    target = tmp_path / script
    target.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / script, target)
    package = tmp_path / "code/bidirectional_interaction"
    package.mkdir(parents=True)
    stub = "import json, sys\nprint(json.dumps(sys.argv[1:]))\n"
    for filename in ("runner.py", "preview.py"):
        (package / filename).write_text(stub, encoding="utf-8")
    command = [executable, "-NoProfile", "-File", str(target), "-RunId", "example",
               "-PythonExecutable", sys.executable, "-InteractionWorkspace"]
    for strategy, options in (("latest", []), ("revision_focus", ["-Preview"])):
        result = subprocess.run([*command, strategy, *options], capture_output=True, check=True)
        assert json.loads(result.stdout) == [
            "--run-id", "example", "--interaction-workspace", strategy]
    invalid = subprocess.run([*command, "unknown"], capture_output=True, check=False)
    assert invalid.returncode != 0 and not invalid.stdout


@pytest.mark.parametrize("strategy", revision.WORKSPACES)
def test_fusion_consumes_published_pair_and_rejects_mismatched_pack(setup, tmp_path, strategy):
    roots, clients, factory, _ = setup
    clients["trf"].actions[1] = ANSWERS[1]
    cli = args(roots, "--interaction-workspace", strategy, "--interaction-rounds", "2")
    root = root_of(runner.run(cli, client_factory=factory))
    config = tmp_path / "fusion-sources.json"
    atomic_write_json(config, {b: str(root) for b in BRANCHES})
    snapshot, origins, *_ = fusion_sources.freeze_sources(tmp_path, config)
    frozen, = snapshot["records"]
    for b in BRANCHES:
        published, = read_jsonl(root / b / "predictions.jsonl")
        assert origins[b]["mode"] == "bidirectional"
        assert frozen["predictions"][b] == published["prediction"]["spans"]
    path = root / "input_snapshot.json"
    inputs = load_json(path)
    if strategy == "revision_focus":
        inputs["revision_prompt_pack"]["suffix_lines"] = True
        atomic_write_json(path, inputs)
        with pytest.raises(ValueError, match="revision prompt pack"):
            fusion_sources.freeze_sources(tmp_path, config)
        del inputs["revision_prompt_pack"]
    else:
        inputs["revision_prompt_pack"] = revision.freeze_bidirectional_revision_pack()
    atomic_write_json(path, inputs)
    with pytest.raises(ValueError, match="revision prompt pack"):
        fusion_sources.freeze_sources(tmp_path, config)
