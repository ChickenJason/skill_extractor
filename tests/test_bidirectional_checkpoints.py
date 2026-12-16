"""Crash recovery and validation for the bidirectional update log."""

import json
from unittest.mock import patch

import pytest

from tests.test_bidirectional_interaction import (
    ANSWERS, BRANCHES, Client, args, root_of, runner, setup,
)
from bidirectional_interaction import checkpoints, state
from common import skill_spans
from common.io_utils import append_jsonl, load_json, read_jsonl
from common.run_contract import bind_checkpoint
from self_annotator import parse_answers


def interrupt_after(setup, monkeypatch, num_updates):
    roots, clients, factory, _ = setup
    count = 0

    def crash(path, record):
        nonlocal count
        append_jsonl(path, record)
        count += 1
        if count == num_updates:
            raise OSError("interrupted after sync")

    with monkeypatch.context() as mp:
        mp.setattr(checkpoints, "append_jsonl", crash)
        with pytest.raises(OSError, match="after sync"):
            runner.run(args(roots, "--interaction-rounds", "2"), client_factory=factory)
    for branch in BRANCHES:
        clients[branch] = Client(branch)
    return runner.PROJECT_ROOT / "output/bidirectional_interaction/experiment"


@pytest.mark.parametrize("count", [1, 3, 4, 5])
def test_torn_last_record_keeps_durable_prefix_and_frozen_inputs(setup, monkeypatch, count):
    _, clients, factory, _ = setup
    root = interrupt_after(setup, monkeypatch, count)
    path = root / checkpoints.UPDATES
    events = read_jsonl(path)
    assert len(events) == count
    assert len(read_jsonl(root / "checkpoints.jsonl")[0]["rounds"]) == 1
    with path.open("ab") as stream:
        stream.write(b'{"idx":1,"round":2,"branch":"\xe4\xb8')

    if count >= 3:
        monkeypatch.setattr(state, "build_workspaces", lambda *_: pytest.fail("regenerated workspace"))
    if count == 5:
        monkeypatch.setattr(runner, "require_credentials", lambda *_: pytest.fail("already complete"))
    with patch.object(runner, "parse_response_with_reconstruction",
                      wraps=runner.parse_response_with_reconstruction) as parse:
        result = runner.run(args(None, "--resume", "--workers", "2"), client_factory=factory)
    assert result["status"] == "completed" and not path.exists()
    missing = 4 - sum("result" in item for item in events)
    assert parse.call_count == sum(len(c.messages) for c in clients.values()) == missing
    if count in (3, 4):
        for branch, client in clients.items():
            if client.messages:
                assert client.messages[0][6]["content"] == events[2]["workspaces"][branch]
    assert len(read_jsonl(root / "usage.jsonl")) == 4
    assert load_json(root / "manifest.json")["usage_summary"]["overall"]["calls"] == 4


def test_compaction_crash_replays_neither_success_nor_failed_attempt_twice(setup, monkeypatch):
    roots, clients, factory, _ = setup
    clients["helpfulness"].actions[2] = RuntimeError("temporary failure")
    write = checkpoints.atomic_write_jsonl
    root = runner.PROJECT_ROOT / "output/bidirectional_interaction/experiment"

    def crash(path, rows):
        write(path, rows)
        if (root / checkpoints.UPDATES).exists():
            raise OSError("snapshot replaced before log cleanup")

    with monkeypatch.context() as mp:
        mp.setattr(checkpoints, "atomic_write_jsonl", crash)
        with pytest.raises(OSError, match="before log cleanup"):
            runner.run(args(roots, "--interaction-rounds", "2"), client_factory=factory)
    assert len(read_jsonl(root / checkpoints.UPDATES)) == 5
    assert len(read_jsonl(root / "checkpoints.jsonl")[0]["rounds"]) == 2
    failed = clients["helpfulness"].messages[-1]
    for branch in BRANCHES:
        clients[branch] = Client(branch)
    result = runner.run(args(None, "--resume"), client_factory=factory)
    assert result["status"] == "completed" and not (root / checkpoints.UPDATES).exists()
    assert not clients["trf"].messages and clients["helpfulness"].messages == [failed]
    rows = read_jsonl(root / "usage.jsonl")
    assert len(rows) == 5
    assert [(r["attempt"], r["status"]) for r in rows[-2:]] == [(1, "request_error"), (2, "complete")]
    assert load_json(root / "manifest.json")["usage_summary"]["overall"]["calls"] == 5


@pytest.mark.parametrize("fault", [
    "bad_json", "idx", "round", "attempt", "prediction", "usage", "overwrite", "early_round",
])
def test_corrupt_committed_update_fails_before_writes_or_requests(setup, monkeypatch, fault):
    root = interrupt_after(setup, monkeypatch, 1)
    path = root / checkpoints.UPDATES
    event = read_jsonl(path)[0]
    if fault == "bad_json":
        with path.open("ab") as stream:
            stream.write(b'{"idx":\n')
    elif fault == "overwrite":
        append_jsonl(path, {**event, "attempt": 2})
    elif fault == "early_round":
        append_jsonl(path, {"idx": 1, "round": 2, "workspaces": {b: "early" for b in BRANCHES}})
    else:
        if fault in ("idx", "round", "attempt"):
            event[fault] = 9
        elif fault == "usage":
            del event["result"]["usage"]["total_tokens"]
        else:
            event["result"]["prediction"] = None
        path.write_text(json.dumps(event) + "\n", encoding="utf-8")
    monkeypatch.setattr(runner, "require_credentials", lambda *_: pytest.fail("unexpected request"))
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        runner.run(args(None, "--resume"))
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("fault", ["span", "foreign", "usage"])
def test_bound_invalid_branch_log_is_never_published(setup, monkeypatch, fault):
    root = interrupt_after(setup, monkeypatch, 1)
    path = root / checkpoints.UPDATES
    event, = read_jsonl(path)
    event.pop("checkpoint_sha256")
    identity = load_json(root / "manifest.json")["config_sha256"]
    if fault == "span":
        event["result"]["prediction"] = {
            "has_skill": True, "spans": [{"text": "SQL", "start": False, "end": 3}]}
    elif fault == "usage":
        event["result"]["usage"]["total_tokens"] = -1
    else:
        identity = "b" * 64
    path.write_text(json.dumps(bind_checkpoint(event, identity)) + "\n", encoding="utf-8")
    monkeypatch.setattr(runner, "require_credentials", lambda *_: pytest.fail("unexpected request"))
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        runner.run(args(None, "--resume"))
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_log_recovery_after_concurrent_partial_failure_preserves_usage(setup, monkeypatch):
    roots, clients, factory, _ = setup
    clients["trf"].actions[1] = {"content": "bad", "usage": {"total_tokens": 23}}
    clients["helpfulness"].actions[1] = {"content": ANSWERS[1], "usage": {"total_tokens": 7}}

    original = checkpoints.save_snapshot

    def snapshot(root, states):
        if (root / checkpoints.UPDATES).exists():
            raise OSError("unavailable")
        original(root, states)

    with monkeypatch.context() as mp:
        mp.setattr(checkpoints, "save_snapshot", snapshot)
        with pytest.raises(OSError, match="unavailable"):
            runner.run(args(roots, "--workers", "2"), client_factory=factory)
    result = runner.run(args(None, "--resume"), client_factory=factory)
    assert result["status"] == "completed"
    assert [len(clients[b].messages) for b in BRANCHES] == [2, 1]
    root = root_of(result)
    totals = load_json(root / "manifest.json")["usage_summary"]["overall"]
    assert totals["calls"] == 3 and totals["total_tokens"] == 30


@pytest.mark.parametrize("source,model,expected", [(".", ".", "exact"), ("\x97", "—", "projected")])
def test_stage3_scans_tags_only_once(source, model, expected, monkeypatch):
    scan = parse_answers.scan_inline_tags
    monkeypatch.setattr(parse_answers, "scan_inline_tags", lambda *_: pytest.fail("repeat scan"))
    content = json.dumps({"annotated_sentence": f"Use <skill>SQL</skill>{model}"})
    with patch.object(skill_spans, "scan_inline_tags", wraps=scan) as scans:
        prediction, audit, _ = skill_spans.parse_stage3_with_annotation(content, "Use SQL" + source)
    assert scans.call_count == 1 and audit["status"] == expected
    assert prediction["spans"] == [{"text": "SQL", "start": 4, "end": 7}]


def test_earlier_valid_round_cannot_undo_a_completed_run(setup, monkeypatch):
    _, _, factory, calls = setup
    root = interrupt_after(setup, monkeypatch, 2)
    path = root / "checkpoints.jsonl"
    initial = path.read_bytes()
    assert runner.run(args(None, "--resume"), client_factory=factory)["status"] == "completed"
    path.write_bytes(initial)
    calls.clear()
    with pytest.raises(ValueError, match="checkpoint progress"):
        runner.run(args(None, "--resume"), client_factory=factory)
    assert path.read_bytes() == initial and not calls
