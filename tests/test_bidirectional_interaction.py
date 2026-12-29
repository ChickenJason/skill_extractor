"""Offline acceptance tests for bounded, synchronous two-branch interaction."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import pytest

CODE_ROOT = Path(__file__).resolve().parents[1] / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from tests.run_fixtures import header, inference_source, publish_results, with_extra_field
from common.run_contract import bind_checkpoint, checked_checkpoint, inference_inputs
from common.io_utils import atomic_write_json, atomic_write_jsonl, load_json, read_jsonl, sha256_json
from common.skill_spans import parse_response_with_reconstruction
from bidirectional_interaction import checkpoints, prompts, runner, sources, state
from bidirectional_interaction.prompts import BRANCHES, prediction_payload


SENTENCE = "Use SQL and Python ."
ANSWERS = [
    '{"annotated_sentence":"Use <skill>SQL</skill> and Python ."}',
    '{"annotated_sentence":"Use SQL and <skill>Python</skill> ."}',
    '{"annotated_sentence":"Use <skill>SQL</skill> and <skill>Python</skill> ."}',
    '{"annotated_sentence":"Use SQL and Python ."}',
]


def prediction(content):
    return parse_response_with_reconstruction(content, SENTENCE)[0]


def test_prediction_payload_uses_original_offsets_for_unsorted_spans():
    value = prediction(ANSWERS[2])
    value["spans"].reverse()
    assert prediction_payload(SENTENCE, value) == json.loads(ANSWERS[2])
    assert value["spans"][0]["text"] == "Python"


def make_sources(root, count=1):
    roots = {}
    for branch_index, branch in enumerate(BRANCHES):
        directory = root / branch
        settings = {
            **inference_source(branch),
            "model": {"name": branch + "-model", "enable_thinking": False, "structured_output": True},
            "generation": {"temperature": branch_index * .5, "max_tokens": 1024 + branch_index,
                           "timeout_seconds": 120., "max_retries": 2},
        }
        rows = {key: [] for key in ("predictions", "statuses", "process", "prompts")}
        snapshots = []
        for idx in range(1, count + 1):
            prompts = {f"stage{i}": f"PRIVATE {branch} idx={idx} actual-stage{i}" for i in (1, 2, 3)}
            raw = {f"stage{i}": {"content": f"PRIVATE {branch} response{i}"} for i in (1, 2)}
            raw["stage1"].update(source="adjudication" if branch == "trf" else "shared_adjudication",
                                 decision_status="unsolved")
            raw["stage3"] = {"content": ANSWERS[branch_index]}
            rows["predictions"].append({"idx": idx, "sentence": SENTENCE,
                                        "prediction": prediction(ANSWERS[branch_index])})
            rows["statuses"].append({"idx": idx, "status": "complete", "error": None})
            rows["process"].append({"idx": idx, "responses": raw})
            rows["prompts"].append({"idx": idx, "prompts": prompts})
            snapshots.append({"idx": idx, "sentence": SENTENCE, "prompts": {
                **prompts, "stage3": prompts["stage3"] if branch == "trf" else "UNUSED TEMPLATE"}})
        for name, records in rows.items():
            atomic_write_jsonl(directory / f"{name}.jsonl", records)
        atomic_write_json(directory / "prompts/records.json", snapshots)
        atomic_write_json(directory / "manifest.json", {**header(branch=branch, records=snapshots),
                                                        "run_id": branch, "settings": settings})
        publish_results(directory)
        roots[branch] = directory
    return roots


class Client:
    def __init__(self, branch, actions=None):
        self.branch, self.actions = branch, actions or {}
        self.messages, self.parameters = [], []

    def chat(self, messages, **kwargs):
        self.messages.append(deepcopy(messages))
        self.parameters.append(kwargs)
        action = self.actions.get(len(self.messages), ANSWERS[BRANCHES.index(self.branch)])
        if isinstance(action, BaseException):
            raise action
        if isinstance(action, dict):
            return action
        return {"content": action}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    roots = make_sources(tmp_path / "sources")
    monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: ("fake-secret", "https://invalid.local"))
    clients = {branch: Client(branch) for branch in BRANCHES}
    factory_calls = []
    def factory(**kwargs):
        factory_calls.append(kwargs)
        return clients[kwargs["settings"].chat_model.removesuffix("-model")]
    return roots, clients, factory, factory_calls


def args(roots=None, *extra):
    cli = ["--run-id", "experiment"]
    if roots:
        cli += ["--trf-run", str(roots["trf"]), "--helpfulness-run", str(roots["helpfulness"])]
    return runner.parse_args([*cli, *extra])


def root_of(result):
    return Path(result.get("run_root", result.get("preview_root")))


def change_rows(path, edit):
    rows = read_jsonl(path)
    edit(rows)
    atomic_write_jsonl(path, rows)
    if path.name in {"predictions.jsonl", "statuses.jsonl", "process.jsonl"}:
        publish_results(path.parent)


def test_limit_before_content_and_single_pass_per_prediction(setup):
    roots, clients, factory, _ = setup
    make_sources(roots["trf"].parent, count=5)
    # Unselected bad rows must still have valid, aligned IDs. Input order cannot choose the subset.
    def damage(rows):
        rows[2]["sentence"] = "Different"
        rows[3]["prediction"] = None
        rows.reverse()
    change_rows(roots["helpfulness"] / "predictions.jsonl", damage)
    change_rows(roots["trf"] / "process.jsonl", lambda rows: rows[4].pop("responses"))
    change_rows(roots["helpfulness"] / "prompts.jsonl", lambda rows: rows[4].pop("prompts"))
    with (
        patch("common.run_contract.load_json", wraps=load_json) as reads,
        patch.object(sources, "validate_settings", wraps=sources.validate_settings) as settings,
        patch.object(sources, "canonical_prediction", wraps=sources.canonical_prediction) as normalize,
        patch.object(sources, "build_task", wraps=prompts.build_task) as task,
        patch.object(state, "canonical_prediction", side_effect=AssertionError("revalidated span")),
        patch.object(prompts, "prediction_payload", wraps=prediction_payload) as render,
        patch.object(runner, "parse_response_with_reconstruction",
                     wraps=parse_response_with_reconstruction) as parse,
    ):
        result = runner.run(args(roots, "--limit", "2", "--interaction-rounds", "3"),
                            client_factory=factory)
    assert [r["idx"] for r in read_jsonl(root_of(result) / "statuses.jsonl")] == [1, 2]
    assert sum(call.args[0].name == "manifest.json" for call in reads.call_args_list) == 2
    assert settings.call_count == 2
    assert normalize.call_count == task.call_count == 4
    assert render.call_count == 12  # Two predictions per sentence and round.
    assert parse.call_count == 12
    assert all(len(client.messages) == 6 for client in clients.values())


@pytest.mark.parametrize("fault", ["duplicate", "missing", "different_ids", "mixed_providers"])
def test_limit_does_not_bypass_source_alignment_or_provider_check(setup, fault):
    roots, clients, factory, _ = setup
    make_sources(roots["trf"].parent, count=2)
    branch = roots["helpfulness"]
    if fault == "mixed_providers":
        path = branch / "manifest.json"
        atomic_write_json(path, {**load_json(path), "provider": {"resolved": "openai"}})
    elif fault == "different_ids":
        for path in branch.glob("*.jsonl"):
            change_rows(path, lambda rows: rows[-1].update(idx=3))
    elif fault == "missing":
        change_rows(branch / "statuses.jsonl", lambda rows: rows.pop())
    else:
        change_rows(branch / "statuses.jsonl", lambda rows: rows.append(rows[-1]))
    with pytest.raises(ValueError):
        runner.run(args(roots, "--limit", "1"), client_factory=factory)
    assert not any(client.messages for client in clients.values())


def test_only_boundary_snapshots_and_one_increment_per_commit(setup, monkeypatch):
    roots, clients, factory, _ = setup
    make_sources(roots["trf"].parent, count=3)
    # Finish one query, pause one at round 1, then finish the third.
    clients["trf"].actions[4] = RuntimeError("offline")
    snapshots, updates, refreshes = [], [], []
    def observe(path, rows):
        rows = list(rows)
        atomic_write_jsonl(path, rows)
        if path.name == "checkpoints.jsonl":
            snapshots.append(sum(len(step[b]["usage_attempts"]) for row in rows
                                 for step in row["rounds"] for b in BRANCHES))
        if path.name == "usage.jsonl":
            refreshes.append(len(rows))

    append = checkpoints.append_jsonl
    def observe_update(path, record):
        append(path, record)
        updates.append(record)

    monkeypatch.setattr(runner, "atomic_write_jsonl", observe)
    monkeypatch.setattr(checkpoints, "atomic_write_jsonl", observe)
    monkeypatch.setattr(checkpoints, "append_jsonl", observe_update)
    with (patch.object(runner, "usage_summary", wraps=runner.usage_summary) as rebuild,
          patch.object(runner, "usage_rows", wraps=runner.usage_rows) as scans,
          patch.object(runner, "add_usage", wraps=runner.add_usage) as update):
        result = runner.run(args(roots, "--interaction-rounds", "3"), client_factory=factory)
    assert result["statuses"] == {"complete": 2, "request_error": 1}
    assert snapshots == refreshes == [0, 14] and scans.call_count == 2
    assert len(updates) == 18
    assert sum("workspaces" in item for item in updates) == 4
    assert sum("result" in item for item in updates) == 14
    assert all("rounds" not in item and "usage_attempts" not in item for item in updates)
    assert not (root_of(result) / checkpoints.UPDATES).exists()
    assert rebuild.call_count == 1 and update.call_count == 14
    assert load_json(root_of(result) / "manifest.json")["usage_summary"]["overall"]["calls"] == 14


@pytest.mark.parametrize("rounds", [1, 2, 3, 5, 10])
def test_private_prefix_and_latest_frozen_pair_only(setup, monkeypatch, rounds):
    roots, clients, factory, factories = setup
    # Raw response formatting must never be copied into a later request.
    clients["trf"].actions = {1: "\t\t" + ANSWERS[2], 2: ANSWERS[3], 3: ANSWERS[0]}
    clients["helpfulness"].actions = {1: ANSWERS[3], 2: ANSWERS[1], 3: ANSWERS[2]}
    result = runner.run(args(roots, "--interaction-rounds", str(rounds)), client_factory=factory)
    assert result["planned_logical_calls"] == 2 * rounds and not result["has_errors"]
    root = root_of(result)
    manifest = load_json(root / "manifest.json")
    assert {"schema_version", "parser_version"}.isdisjoint(manifest)
    assert {"template_sha256", "prompts_sha256"}.isdisjoint(manifest)
    snapshot = load_json(root / "input_snapshot.json")["records"][0]
    steps = read_jsonl(root / "checkpoints.jsonl")[0]["rounds"]
    previous = {branch: snapshot["branches"][branch]["prediction"] for branch in BRANCHES}
    names = {"trf": "TRF", "helpfulness": "Helpfulness"}
    for i in range(rounds):
        assert (steps[i]["round"], steps[i]["source_round"]) == (i + 1, i)
        for branch, peer in (("trf", "helpfulness"), ("helpfulness", "trf")):
            messages = clients[branch].messages[i]
            source = snapshot["branches"][branch]
            assert [m["role"] for m in messages] == ["user", "assistant"] * 3 + ["user", "user"]
            assert messages[:6] == source["prefix"] == clients[branch].messages[0][:6]
            assert [m["content"] for m in messages[:6]] == [
                f"PRIVATE {branch} idx=1 actual-stage1", f"PRIVATE {branch} response1",
                f"PRIVATE {branch} idx=1 actual-stage2", f"PRIVATE {branch} response2",
                f"PRIVATE {branch} idx=1 actual-stage3", ANSWERS[BRANCHES.index(branch)],
            ]
            assert f"PRIVATE {peer}" not in json.dumps(messages)
            assert "UNUSED TEMPLATE" not in json.dumps(messages)
            workspace = messages[6]["content"]
            assert workspace == steps[i][branch]["workspace"]
            assert f"Current interaction round: {i + 1} of {rounds}\n" in workspace
            assert f"Prediction source round: {i}\n" in workspace
            if i:
                assert f"produced during interaction round {i}." in workspace
                assert "original Stage 3" not in workspace
            else:
                assert "Round 0 refers to the original Stage 3 predictions" in workspace
            own = json.dumps(prediction_payload(SENTENCE, previous[branch]))
            other = json.dumps(prediction_payload(SENTENCE, previous[peer]))
            assert workspace.count("annotated_sentence") == 2
            assert workspace.endswith(
                f"Your previous prediction ({names[branch]}):\n{own}\n\n"
                f"Other branch's previous prediction ({names[peer]}):\n{other}"
            )
            assert "\t\t" not in workspace
            task = messages[7]["content"]
            assert task == source["task"] == clients[branch].messages[0][7]["content"]
            assert task.startswith(f"You are the {names[branch]} expert.\n\n")
            assert task.endswith(f"Target sentence: {json.dumps(SENTENCE)}")
            assert all(text in task for text in (
                "your own expert perspective", "the other expert's previous prediction as a reference",
                "in your own previous prediction", "your own analysis justify a change",
                "Otherwise, retain it", "not required to reach agreement",
                "exactly one field: annotated_sentence",
            ))
        trf_task, helpfulness_task = (clients[b].messages[i][-1]["content"] for b in BRANCHES)
        assert trf_task.replace("TRF", "Helpfulness", 1) == helpfulness_task
        previous = {branch: steps[i][branch]["prediction"] for branch in BRANCHES}
    for i, branch in enumerate(BRANCHES):
        assert all(parameters == {"temperature": i * .5, "max_tokens": 1024 + i}
                   for parameters in clients[branch].parameters)
        assert read_jsonl(root / branch / "predictions.jsonl")[0]["prediction"] == previous[branch]
    assert len(factories) == 2
    assert len(read_jsonl(root / "rounds.jsonl")) == rounds
    assert all(len(client.messages) == rounds for client in clients.values())
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Completed resume calls credentials"))
    assert runner.run(args(None, "--resume"))["status"] == "completed"


@pytest.mark.parametrize("branch", BRANCHES)
@pytest.mark.parametrize("round_number", [1, 2, 3])
@pytest.mark.parametrize("kind", ["request", "format"])
def test_single_branch_failure_resumes_frozen_input_only(setup, branch, round_number, kind):
    roots, clients, factory, _ = setup
    clients[branch].actions[round_number] = (RuntimeError("fake-secret unavailable")
                                           if kind == "request" else '{"annotated_sentence":"rewritten"}')
    result = runner.run(args(roots, "--interaction-rounds", "3"), client_factory=factory)
    root = root_of(result)
    assert result["has_errors"]
    assert all(len(client.messages) == round_number for client in clients.values())
    assert len(read_jsonl(root / "rounds.jsonl")) == round_number - 1
    assert read_jsonl(root / "trf/predictions.jsonl")[0]["prediction"] is None
    assert "fake-secret" not in (root / "checkpoints.jsonl").read_text(encoding="utf-8")
    failed_messages = deepcopy(clients[branch].messages[-1])
    for directory in roots.values():
        (directory / "manifest.json").unlink()
        (directory / "process.jsonl").unlink()
    for key in BRANCHES:
        clients[key] = Client(key)
    result = runner.run(args(None, "--resume"), client_factory=factory)
    assert not result["has_errors"]
    assert clients[branch].messages[0] == failed_messages
    assert len(clients[branch].messages) == 4 - round_number
    peer = next(key for key in BRANCHES if key != branch)
    assert len(clients[peer].messages) == 3 - round_number
    assert "rewritten" not in json.dumps([client.messages for client in clients.values()])


def test_completed_resume_trusts_history_and_rebuilds_totals_once(setup, monkeypatch):
    roots, _, factory, _ = setup
    result = runner.run(args(roots, "--interaction-rounds", "3"), client_factory=factory)
    root = root_of(result)
    before = load_json(root / "manifest.json")["usage_summary"]
    def edit(rows):
        first = rows[0]["rounds"][0]["trf"]
        first.update(content="historical text", workspace="archived workspace")
        first["usage_attempts"][0]["status"] = "format_error"
        rows[0]["rounds"][-1]["helpfulness"]["content"] = "archived final text"
    change_rows(root / "checkpoints.jsonl", edit)
    # An external edit is never trusted. Only a bound fixture can exercise the
    # no-reparse path for previously committed, opaque conversation history.
    path = root / "checkpoints.jsonl"
    changed = path.read_bytes()
    with pytest.raises(ValueError, match="checkpoint identity"):
        runner.run(args(None, "--resume"))
    assert path.read_bytes() == changed
    rows = read_jsonl(path)
    rows[0].pop("checkpoint_sha256")
    rows[0] = bind_checkpoint(rows[0], load_json(root / "manifest.json")["config_sha256"])
    atomic_write_jsonl(path, rows)
    def unexpected(*args, **kwargs):
        pytest.fail("completed resume attempted to replay or validate history")
    monkeypatch.setattr(runner, "require_credentials", unexpected)
    monkeypatch.setattr(runner, "parse_response_with_reconstruction", unexpected)
    monkeypatch.setattr(state, "build_workspaces", unexpected)
    monkeypatch.setattr(sources, "canonical_prediction", unexpected)
    with patch.object(runner, "usage_summary", wraps=runner.usage_summary) as rebuild:
        assert runner.run(args(None, "--resume"))["status"] == "completed"
        assert rebuild.call_count == 1
    assert load_json(root / "manifest.json")["usage_summary"] == before
    assert read_jsonl(root / "usage.jsonl")[0]["status"] == "format_error"
    assert read_jsonl(root / "helpfulness/predictions.jsonl")[0]["prediction"] == prediction(ANSWERS[1])


@pytest.mark.parametrize("damage", ["foreign", "bad_span", "earlier_span", "model"])
def test_resume_rejects_foreign_or_invalid_predictions(setup, damage):
    roots, _, factory, _ = setup
    options = ("--interaction-rounds", "2") if damage == "earlier_span" else ()
    root = root_of(runner.run(args(roots, *options), client_factory=factory))
    path = root / "checkpoints.jsonl"
    rows = read_jsonl(path)
    if damage == "foreign":
        other = root_of(runner.run(args(roots, "--run-id", "other"), client_factory=factory))
        path.write_bytes((other / path.name).read_bytes())
    elif damage in ("bad_span", "earlier_span"):
        rows[0].pop("checkpoint_sha256")
        step = rows[0]["rounds"][0 if damage == "earlier_span" else -1]
        step["trf"]["prediction"] = {
            "has_skill": True, "spans": [{"start": 100000, "end": 100005, "text": "wrong"}]}
        rows[0] = bind_checkpoint(rows[0], load_json(root / "manifest.json")["config_sha256"])
        atomic_write_jsonl(path, rows)
    else:
        manifest = load_json(root / "manifest.json")
        manifest["settings"]["branches"]["trf"]["model"]["name"] += "-changed"
        atomic_write_json(root / "manifest.json", manifest)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        runner.run(args(None, "--resume"), client_factory=factory)
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_progress_only_reads_current_round(setup):
    roots, _, factory, _ = setup
    root = root_of(runner.run(args(roots, "--interaction-rounds", "3"), client_factory=factory))
    record = load_json(root / "input_snapshot.json")["records"][0]
    checkpoint = read_jsonl(root / "checkpoints.jsonl")[0]

    class LatestOnly(list):
        def __iter__(self):
            pytest.fail("progress scanned previous rounds")

        def __getitem__(self, index):
            assert index == -1
            return super().__getitem__(index)

    identity = load_json(root / "manifest.json")["config_sha256"]
    checked_checkpoint(checkpoint, identity)
    checkpoint["rounds"] = LatestOnly(checkpoint["rounds"])
    restored = state.QueryState(record, 3, checkpoint, identity=identity)
    assert restored.completed_rounds == 3 and restored.status_record()["status"] == "complete"
    assert restored.prediction("trf") == prediction(ANSWERS[0])


@pytest.mark.parametrize("damage", ["workspace", "prediction", "attempts", "tokens"])
def test_resume_requires_usable_current_inputs_and_readable_usage(setup, damage):
    roots, clients, factory, _ = setup
    clients["helpfulness"].actions[2] = RuntimeError("pause")
    root = root_of(runner.run(args(roots, "--interaction-rounds", "3"), client_factory=factory))
    rows = read_jsonl(root / "checkpoints.jsonl")
    current = rows[0]["rounds"][-1]
    if damage == "workspace":
        del current["helpfulness"]["workspace"]
    elif damage == "prediction":
        current["trf"]["prediction"] = None
    elif damage == "attempts":
        current["helpfulness"]["usage_attempts"] = {}
    else:
        del current["helpfulness"]["usage_attempts"][0]["usage"]["prompt_tokens"]
    atomic_write_jsonl(root / "checkpoints.jsonl", rows)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="idx=1 round=2"):
        runner.run(args(None, "--resume"), client_factory=factory)
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert all(len(c.messages) == 2 for c in clients.values())


@pytest.mark.parametrize("persisted", [1, 2, 3, 5, 6])
@pytest.mark.parametrize("after_commit", [False, True])
def test_interruption_on_each_side_preserves_only_durable_responses(setup, monkeypatch, persisted, after_commit):
    roots, clients, factory, _ = setup
    append = checkpoints.append_jsonl
    successful = 0
    def crash(path, record):
        nonlocal successful
        successful += int("result" in record)
        if successful == persisted:
            if after_commit:
                append(path, record)
            raise KeyboardInterrupt()
        append(path, record)
    monkeypatch.setattr(checkpoints, "append_jsonl", crash)
    with pytest.raises(KeyboardInterrupt):
        runner.run(args(roots, "--interaction-rounds", "3"), client_factory=factory)
    monkeypatch.setattr(checkpoints, "append_jsonl", append)
    for branch in BRANCHES:
        clients[branch] = Client(branch)
    result = runner.run(args(None, "--resume"), client_factory=factory)
    assert not result["has_errors"]
    assert sum(len(client.messages) for client in clients.values()) == 6 - persisted + (not after_commit)
    assert len(read_jsonl(root_of(result) / "rounds.jsonl")) == 3
    assert len(read_jsonl(root_of(result) / "usage.jsonl")) == 6
    assert load_json(root_of(result) / "manifest.json")["usage_summary"]["overall"]["calls"] == 6


def test_invalid_source_is_skipped_and_other_queries_continue(setup):
    roots, clients, factory, _ = setup
    make_sources(roots["trf"].parent, count=3)
    change_rows(roots["helpfulness"] / "statuses.jsonl",
                lambda rows: rows[1].update(status="request_error", error={"message": "source failed"}))
    clients["trf"].actions[1] = RuntimeError("query 1 failed")
    result = runner.run(args(roots, "--interaction-rounds", "2"), client_factory=factory)
    statuses = read_jsonl(root_of(result) / "statuses.jsonl")
    assert [row["status"] for row in statuses] == ["request_error", "skipped_source_invalid", "complete"]
    assert [row["completed_rounds"] for row in statuses] == [0, 0, 2]
    assert len(clients["trf"].messages) == len(clients["helpfulness"].messages) == 3
    assert [row["idx"] for row in read_jsonl(root_of(result) / "usage.jsonl")] == [1, 1, 3, 3, 3, 3]


def test_agreement_does_not_stop_early(setup):
    roots, clients, factory, _ = setup
    clients["helpfulness"].actions = {i: ANSWERS[0] for i in range(1, 4)}
    result = runner.run(args(roots, "--interaction-rounds", "3"), client_factory=factory)
    assert len(clients["trf"].messages) == len(clients["helpfulness"].messages) == 3
    assert all(row["agrees"] for row in read_jsonl(root_of(result) / "rounds.jsonl"))


def test_failed_attempts_and_cache_totals_survive_resume_and_reprojection(setup, monkeypatch):
    roots, clients, factory, _ = setup
    usage = {"prompt_tokens": 60, "completion_tokens": 5, "total_tokens": 65, "cached_tokens": 30}
    small = {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
    zero = dict.fromkeys(usage, 0)
    clients["trf"].actions = {
        1: {"content": "invalid JSON", "usage": usage},
        2: {"content": ANSWERS[2], "usage": small},
        3: {"content": ANSWERS[3], "usage": usage},
    }
    clients["helpfulness"].actions = {
        1: RuntimeError("offline"),
        2: {"content": ANSWERS[3], "usage": usage},
    }
    first = runner.run(args(roots, "--interaction-rounds", "2"), client_factory=factory)
    root = root_of(first)
    assert first["has_errors"] and not read_jsonl(root / "rounds.jsonl")
    assert read_jsonl(root / "usage.jsonl") == [
        {"idx": 1, "round": 1, "branch": "trf", "attempt": 1, "status": "format_error", "usage": usage},
        {"idx": 1, "round": 1, "branch": "helpfulness", "attempt": 1, "status": "request_error", "usage": zero},
    ]
    assert load_json(root / "manifest.json")["usage_summary"]["overall"]["total_tokens"] == 65
    assert not runner.run(args(None, "--resume"), client_factory=factory)["has_errors"]
    for client in clients.values():
        assert client.messages[0] == client.messages[1]
        assert "invalid JSON" not in json.dumps(client.messages[2])
    rows = read_jsonl(root / "usage.jsonl")
    assert [(r["round"], r["branch"], r["attempt"]) for r in rows] == [
        (1, "trf", 1), (1, "trf", 2), (1, "helpfulness", 1), (1, "helpfulness", 2),
        (2, "trf", 1), (2, "helpfulness", 1),
    ]
    assert rows[1]["usage"] == {**small, "cached_tokens": 0}
    assert rows[-1]["usage"] == zero
    manifest = load_json(root / "manifest.json")
    summary = manifest.pop("usage_summary")
    assert summary["overall"] == {
        "calls": 6, "prompt_tokens": 190, "completion_tokens": 17, "total_tokens": 207,
        "cached_tokens": 90, "uncached_tokens": 100, "cache_hit_rate": 90 / 190,
    }
    assert summary["by_branch"]["trf"]["total_tokens"] == 142
    assert summary["by_branch"]["helpfulness"]["cached_tokens"] == 30
    assert summary["by_round"]["1"]["trf"]["calls"] == 2
    assert summary["by_round"]["1"]["trf"]["cache_hit_rate"] == 30 / 70
    assert summary["by_round"]["2"]["helpfulness"]["cache_hit_rate"] is None

    # Simulate missing projections after a successful checkpoint commit.
    (root / "usage.jsonl").unlink()
    atomic_write_json(root / "manifest.json", manifest)
    monkeypatch.setattr(runner, "require_credentials", lambda *_: pytest.fail("replaying a completed run"))
    for _ in range(2):
        runner.run(args(None, "--resume"), client_factory=factory)
        assert read_jsonl(root / "usage.jsonl") == rows
        assert load_json(root / "manifest.json")["usage_summary"] == summary


def test_workspace_reconstructs_original_characters_and_excludes_raw_annotations(setup):
    roots, clients, factory, _ = setup
    original = SENTENCE + "\x97"
    for i, source in enumerate(roots.values()):
        change_rows(source / "predictions.jsonl", lambda rows: rows[0].update(sentence=original))
        baseline = json.loads(ANSWERS[i])["annotated_sentence"] + "\x97"
        change_rows(source / "process.jsonl", lambda rows: rows[0]["responses"]["stage3"].update(
            content=json.dumps({"annotated_sentence": baseline})))
    path = roots["trf"] / "prompts/records.json"
    snapshots = load_json(path)
    snapshots[0]["sentence"] = original
    atomic_write_json(path, snapshots)
    manifest_path = roots["trf"] / "manifest.json"
    atomic_write_json(manifest_path, {**load_json(manifest_path), "input_sha256": sha256_json(inference_inputs(snapshots))})
    publish_results(roots["trf"])
    # The shared parser can recover a changed dash outside a uniquely matched tagged span.
    tagged = json.loads(ANSWERS[2])["annotated_sentence"]
    for client in clients.values():
        client.actions = {1: json.dumps({"annotated_sentence": tagged + "—"}),
                          2: json.dumps({"annotated_sentence": original})}
    result = runner.run(args(roots, "--interaction-rounds", "2"), client_factory=factory)
    assert not result["has_errors"]
    for client in clients.values():
        workspace = client.messages[1][6]["content"]
        assert workspace.count(json.dumps({"annotated_sentence": tagged + "\x97"}, ensure_ascii=False)) == 2
        assert "—" not in workspace


def test_preview_default_round_count_and_prepared_run_without_credentials(setup, monkeypatch):
    roots, _, factory, _ = setup
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Preview credentials"))
    preview = runner.run(args(roots), preview=True)
    assert preview["interaction_rounds"] == 1 and preview["planned_logical_calls"] == 2
    assert not preview["has_errors"]
    assert ".previews" in root_of(preview).parts
    steps = read_jsonl(root_of(preview) / "checkpoints.jsonl")[0]["rounds"]
    assert all("Prediction source round: 0" in steps[0][branch]["workspace"] for branch in BRANCHES)
    assert (root_of(preview) / "usage.jsonl").read_bytes() == b""
    usage = load_json(root_of(preview) / "manifest.json")["usage_summary"]["overall"]
    assert usage["calls"] == 0 and usage["cache_hit_rate"] is None
    def missing(*_args, **_kwargs):
        raise ValueError("Missing credentials")
    monkeypatch.setattr(runner, "require_credentials", missing)
    with pytest.raises(ValueError, match="Missing credentials"):
        runner.run(args(roots), client_factory=factory)
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: ("fake-secret", "https://invalid.local"))
    assert not runner.run(args(None, "--resume"), client_factory=factory)["has_errors"]


def test_all_invalid_sources_need_no_credentials_or_client(setup, monkeypatch):
    roots, clients, factory, _ = setup
    change_rows(roots["trf"] / "statuses.jsonl",
                lambda rows: rows[0].update(status="pending"))
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("No eligible queries"))
    result = runner.run(args(roots), client_factory=factory)
    assert result["statuses"] == {"skipped_source_invalid": 1}
    assert result["has_errors"] and result["planned_logical_calls"] == 0
    assert not any(client.messages for client in clients.values())


@pytest.mark.parametrize("malformed", [None, "not JSON", "[]", '{"annotated_sentence":3}'])
def test_malformed_model_content_becomes_resumable_format_error(setup, malformed):
    roots, clients, factory, _ = setup
    clients["trf"].actions[1] = malformed
    result = runner.run(args(roots), client_factory=factory)
    status = read_jsonl(root_of(result) / "statuses.jsonl")[0]
    assert status["status"] == "format_error" and status["completed_rounds"] == 0
    assert status["branches"]["helpfulness"]["status"] == "complete"


@pytest.mark.parametrize("damage", ["sentence", "duplicate", "missing_prompt", "missing_stage3", "span", "tags"])
def test_bad_sources_fail_before_writes_or_calls(setup, damage):
    roots, clients, factory, _ = setup
    peer = roots["helpfulness"]
    if damage == "sentence":
        change_rows(peer / "predictions.jsonl", lambda rows: rows[0].update(sentence="Different"))
    elif damage == "duplicate":
        change_rows(peer / "statuses.jsonl", lambda rows: rows.append(deepcopy(rows[0])))
    elif damage == "missing_prompt":
        (peer / "prompts.jsonl").unlink()
    elif damage == "missing_stage3":
        change_rows(peer / "prompts.jsonl", lambda rows: rows[0]["prompts"].update(stage3=None))
    elif damage == "span":
        change_rows(peer / "predictions.jsonl", lambda rows: rows[0]["prediction"]["spans"][0].update(start=0))
    else:
        for directory in roots.values():
            change_rows(directory / "predictions.jsonl", lambda rows: rows[0].update(
                sentence="literal <skill> text", prediction={"has_skill": False, "spans": []}))
    with pytest.raises((ValueError, FileNotFoundError)):
        runner.run(args(roots), client_factory=factory)
    assert not (runner.PROJECT_ROOT / "output/bidirectional_interaction/experiment").exists()
    assert not any(client.messages for client in clients.values())


@pytest.mark.parametrize("extra", [("--interaction-rounds", "2"), ("--limit", "1"), ("--trf-run", "elsewhere")])
def test_resume_conflicts_do_not_modify_outputs(setup, extra):
    roots, _, factory, _ = setup
    result = runner.run(args(roots), client_factory=factory)
    root = root_of(result)
    before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="conflict"):
        runner.run(args(None, "--resume", *extra), client_factory=factory)
    assert before == {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("damage", [
    "source_round", "round", "prediction", "status", "idx", "version", "schema",
    "missing_prefix", "changed_response", "missing_task", "missing_rounds", "provider",
])
def test_damaged_checkpoints_rejected_before_calls(setup, damage):
    roots, clients, factory, _ = setup
    result = runner.run(args(roots), client_factory=factory)
    root = root_of(result)
    if damage in ("version", "schema"):
        manifest = load_json(root / "manifest.json")
        if damage == "version":
            manifest["parser_version"] = "retired"
        else:
            manifest["schema_version"] = 1
        atomic_write_json(root / "manifest.json", manifest)
    elif damage == "provider":
        path = roots["trf"] / "manifest.json"
        atomic_write_json(path, {**load_json(path), "provider": {"resolved": "openai"}})
    elif damage in ("missing_prefix", "changed_response", "missing_task"):
        snapshot = load_json(root / "input_snapshot.json")
        source = snapshot["records"][0]["branches"]["trf"]
        if damage == "changed_response":
            source["prefix"][1]["content"] += "CHANGED"
        else:
            del source[damage.removeprefix("missing_")]
        atomic_write_json(root / "input_snapshot.json", snapshot)
    else:
        rows = read_jsonl(root / "checkpoints.jsonl")
        slot = rows[0]["rounds"][0]["trf"]
        if damage == "round":
            rows[0]["rounds"][0]["round"] = 2
        elif damage == "source_round":
            rows[0]["rounds"][0]["source_round"] = 1
        elif damage == "missing_rounds":
            rows[0]["rounds"].clear()
        elif damage == "prediction":
            del slot["prediction"]
        elif damage == "status":
            slot["status"] = "pending"
        else:
            rows.append(deepcopy(rows[0]))
        atomic_write_jsonl(root / "checkpoints.jsonl", rows)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        runner.run(args(None, "--resume"), client_factory=factory)
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert all(len(client.messages) == 1 for client in clients.values())


@pytest.mark.parametrize("extra", [
    ("--interaction-rounds", "0"), ("--interaction-rounds", "-1"), ("--limit", "0"),
    ("--workers", "0"), ("--workers", "-1"), ("--workers", "1.5"),
])
def test_invalid_parameters(setup, extra):
    with pytest.raises(SystemExit):
        args(setup[0], *extra)


def test_no_overwrite_and_failure_exit_status(setup, monkeypatch):
    roots, clients, factory, _ = setup
    runner.run(args(roots), client_factory=factory)
    with pytest.raises(FileExistsError):
        runner.run(args(roots), client_factory=factory)
    monkeypatch.setattr(runner, "run", lambda *a, **kw: {"has_errors": True})
    assert runner.main(["--run-id", "experiment", "--resume", "--no-progress"]) == 1


def test_powershell_script_forwards_options(setup, tmp_path):
    executable = shutil.which("pwsh") or shutil.which("powershell")
    if not executable:
        pytest.skip("PowerShell is unavailable")
    scripts = tmp_path / "app/scripts/bidirectional_interaction"
    scripts.mkdir(parents=True)
    original = CODE_ROOT.parent / "scripts/bidirectional_interaction/run.ps1"
    shutil.copyfile(original, scripts / "run.ps1")
    package = tmp_path / "app/code/bidirectional_interaction"
    package.mkdir(parents=True)
    for name in ("preview.py", "runner.py"):
        (package / name).write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    def invoke(*options):
        result = subprocess.run([executable, "-NoProfile", "-File", str(scripts / "run.ps1"),
                                 "-RunId", "script-test", "-PythonExecutable", sys.executable, *options],
                                capture_output=True, text=True, check=True)
        return json.loads(result.stdout)
    actual = invoke("-TrfRun", "trf source", "-HelpfulnessRun", "peer source",
                    "-InteractionRounds", "3", "-Limit", "1", "-Preview", "-NoProgress")
    assert actual == ["--run-id", "script-test", "--trf-run", "trf source", "--helpfulness-run", "peer source",
                      "--interaction-rounds", "3", "--limit", "1", "--no-progress"]
    assert invoke("-Resume") == ["--run-id", "script-test", "--resume"]
    assert invoke("-Resume", "-Workers", "4") == [
        "--run-id", "script-test", "--workers", "4", "--resume"]
    for invalid in ("0", "-1", "1.5"):
        with pytest.raises(subprocess.CalledProcessError):
            invoke("-Resume", "-Workers", invalid)


def test_completed_resume_does_not_render_review_messages(setup, monkeypatch):
    roots, _, factory, calls = setup
    root = root_of(runner.run(args(roots, "--interaction-rounds", "2"), client_factory=factory))
    before = (root / "input_snapshot.json").read_bytes()
    for module, renderer in ((sources, "build_task"), (state, "build_workspaces"), (state, "render_messages")):
        monkeypatch.setattr(module, renderer, lambda *_: pytest.fail("Unexpected render"))
    calls.clear()
    assert not runner.run(args(None, "--resume"), client_factory=factory)["has_errors"]
    assert not calls
    assert (root / "input_snapshot.json").read_bytes() == before


def test_changed_serializer_only_applies_to_new_workspaces(setup, monkeypatch):
    roots, clients, factory, _ = setup
    clients["helpfulness"].actions[1] = RuntimeError("retry")
    runner.run(args(roots, "--interaction-rounds", "2"), client_factory=factory)
    monkeypatch.setattr(prompts, "prediction_payload",
                        lambda sent, pred: {"changed": prediction_payload(sent, pred)})
    assert not runner.run(args(None, "--resume"), client_factory=factory)["has_errors"]
    assert clients["helpfulness"].messages[1] == clients["helpfulness"].messages[0]
    assert [len(clients[b].messages) for b in BRANCHES] == [2, 3]
    for client in clients.values():
        assert '"changed"' in client.messages[-1][-2]["content"]


@pytest.mark.parametrize("branch", BRANCHES)
def test_preview_reads_changed_source_prompt(setup, branch):
    roots, _, _, _ = setup
    if branch == "trf":
        path = roots[branch] / "prompts/records.json"
        rows = load_json(path)
        rows[0]["prompts"]["stage1"] += " external prompt"
        atomic_write_json(path, rows)
    else:
        change_rows(roots[branch] / "prompts.jsonl", lambda rows: rows[0]["prompts"].update(stage3="swapped"))
    root = root_of(runner.run(args(roots), preview=True))
    record = load_json(root / "input_snapshot.json")["records"][0]
    prefix = record["branches"][branch]["prefix"]
    if branch == "trf":
        assert prefix[0]["content"].endswith(" external prompt")
    else:
        assert prefix[4]["content"] == "swapped"


@pytest.mark.parametrize("bad", [-1, True, "invalid", 0.5])
def test_malformed_usage_retries_only_failed_branch(setup, bad):
    roots, clients, factory, _ = setup
    clients["trf"].actions[1] = {"content": ANSWERS[0], "usage": {"total_tokens": bad}}
    result = runner.run(args(roots, "--interaction-rounds", "1"), client_factory=factory)
    assert result["has_errors"]
    row = read_jsonl(root_of(result) / "usage.jsonl")[0]
    assert row["status"] == "format_error" and row["usage"]["total_tokens"] == 0
    assert not runner.run(args(None, "--resume"), client_factory=factory)["has_errors"]
    assert [len(clients[b].messages) for b in BRANCHES] == [2, 1]


@pytest.mark.parametrize("branch", BRANCHES)
def test_retry_uses_saved_user_text_and_task_without_comparison(setup, branch):
    roots, clients, factory, _ = setup
    clients[branch].actions[1] = RuntimeError("retry")
    root = root_of(runner.run(args(roots), client_factory=factory))
    path = root / "input_snapshot.json"
    snapshot = load_json(path)
    source = snapshot["records"][0]["branches"][branch]
    source["prefix"][0]["content"] = "Updated user text"
    source["task"] = "Updated review task"
    atomic_write_json(path, snapshot)
    assert not runner.run(args(None, "--resume"), client_factory=factory)["has_errors"]
    first, retry = clients[branch].messages
    assert retry[:6] == source["prefix"]
    assert retry[-2] == first[-2]
    assert retry[-1]["content"] == source["task"]
    assert load_json(path) == snapshot


def test_bidirectional_snapshot_fields_are_checked_with_intact_record_digest(setup):
    roots, _, factory, _ = setup
    root = root_of(runner.run(args(roots), client_factory=factory))
    path = root / "input_snapshot.json"
    original = load_json(path)
    assert set(original) == {"records"}
    for field in ("parser_version", "future"):
        atomic_write_json(path, {**original, field: 1})
        with pytest.raises(ValueError, match="bidirectional snapshot fields"):
            runner.run(args(None, "--resume"), client_factory=factory)


@pytest.mark.parametrize("layer,field", [
    ((), "prompts_sha256"), ((), "template_sha256"), ((), "future"),
    (("settings",), "parser_version"), (("settings", "branches", "trf"), "future"),
    (("sources", "trf"), "schema_version"), (("sources", "helpfulness"), "prompt_schema"),
])
def test_resume_rejects_extra_manifest_fields_with_valid_identity(setup, layer, field):
    roots, clients, factory, _ = setup
    clients["trf"].actions[1] = RuntimeError("retry")
    root = root_of(runner.run(args(roots), client_factory=factory))
    path = root / "manifest.json"
    manifest = with_extra_field(load_json(path), layer, field, "a" * 64)
    atomic_write_json(path, manifest)
    before = {f.name: f.read_bytes() for f in root.iterdir() if f.is_file()}
    with pytest.raises(ValueError, match=field):
        runner.run(args(None, "--resume"), client_factory=factory)
    assert all(len(client.messages) == 1 for client in clients.values())
    assert before == {f.name: f.read_bytes() for f in root.iterdir() if f.is_file()}
