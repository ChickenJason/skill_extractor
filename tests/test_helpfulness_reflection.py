"""Offline Helpfulness reflection, frozen dialogue and exact-stage recovery."""

import json
import re
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest
from common import checkpoint_log
from common.initial_assessment import consensus_answer
from common.io_utils import (
    atomic_write_json,
    atomic_write_jsonl,
    load_json,
    read_jsonl,
    sha256_json,
)
from common.run_contract import bind_checkpoint, inference_inputs
from helpfulness_interaction import reflection, reflection_runner, runner

from tests import test_helpfulness_sampling
from tests.run_fixtures import publish_results
from tests.test_helpfulness_sampling import EMPTY, POSITIVE, PROJECT_ROOT, change_json, save_source
from tests.test_trf_interaction import (
    remember_workspace_stage3,
    rendered_reflection_stage,
    track_reflection_calls,
    workspace_stage3_reply,
)

sampling_setup = test_helpfulness_sampling.setup


def add_conversations(source):
    records = load_json(source / "prompts/records.json")
    processes, prompts = [], []
    for record in records:
        ratings = {"helpfulness": [
            {"example_id": item["example_id"], "score": 1, "reason": "Baseline reason."}
            for item in record["example_id_map"]
        ]}
        prompts.append({"idx": record["idx"], "prompts": record["prompts"]})
        processes.append({
            "idx": record["idx"], "retrieval": deepcopy(record["retrieval"]),
            "responses": {"stage1": consensus_answer(record), "stage2": {"content": json.dumps(ratings)},
                          "stage3": {"content": '{"annotated_sentence":"Use <skill>SQL</skill> ."}'}},
        })
    atomic_write_jsonl(source / "prompts.jsonl", prompts)
    atomic_write_jsonl(source / "process.jsonl", processes)
    publish_results(source)


@pytest.fixture
def setup(sampling_setup, monkeypatch):
    project, source = sampling_setup
    add_conversations(source)
    monkeypatch.setattr(reflection_runner, "require_credentials",
                        lambda *_args, **_kwargs: ("fake-secret", "https://invalid.local"))
    return project, source


def args(source, *extra):
    return runner.parse_args(["--run-id", "reflection", "--variant", "self_reflection",
                              "--helpfulness-run", str(source), "--limit", "1", *extra])


def resume_args(*extra):
    return runner.parse_args(["--run-id", "reflection", "--resume", *extra])


def group(result):
    return Path(result.get("run_root", result.get("preview_root"))) / reflection.GROUP


FAKE_USAGE = {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10, "cached_tokens": 3}


class ReflectionClient:
    def __init__(self, actions=None):
        self.actions = actions or {}
        self.messages, self.parameters = [], []
        self._baseline_stage3 = {}

    def chat(self, messages, **kwargs):
        self.messages.append(deepcopy(messages))
        self.parameters.append(kwargs)
        remember_workspace_stage3(messages, self._baseline_stage3)
        action = self.actions.get(len(self.messages))
        if isinstance(action, BaseException):
            raise action
        if action is None:
            stage = rendered_reflection_stage(messages)
            number = int(re.search(r"Self-reflection round (\d+)\.", messages[-1]["content"]).group(1))
            if stage == 1:
                ids = [int(i) for i in re.findall(r"Example (\d+):", messages[0]["content"])]
                action = json.dumps({"helpfulness": [
                    {"example_id": i, "score": (number + i) % 5 + 1,
                     "reason": f'Round {number}: "example {i}".\nUseful.'} for i in reversed(ids)
                ]})
            else:
                action = workspace_stage3_reply(messages, self._baseline_stage3)
        return {"content": action, "usage": dict(FAKE_USAGE)}


@pytest.mark.parametrize("rounds", [0, 1, 3])
def test_full_history_dynamic_scores_last_round_and_minimal_outputs(setup, monkeypatch, rounds):
    _, source = setup
    client = ReflectionClient({2: '{"annotated_sentence":"Use SQL ."}'})
    if rounds == 0:
        monkeypatch.setattr(reflection_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Zero rounds"))
    result = runner.run(args(source, "--reflection-rounds", str(rounds)), client_factory=lambda **_: client)
    output = group(result)
    assert not result["has_errors"]
    assert {p.name for p in output.parent.iterdir()} == {"manifest.json", "input_snapshot.json", reflection.GROUP}
    assert {p.name for p in output.iterdir()} == {"checkpoints.jsonl", "predictions.jsonl", "statuses.jsonl"}
    assert len(client.messages) == 2 * rounds
    frozen = load_json(output.parent / "input_snapshot.json")["records"][0]
    if rounds:
        assert frozen["reflection_prefix"].startswith("Self-reflection. Review the existing extraction")
        assert "Target sentence:" in frozen["reflection_prefix"]
    checkpoint = read_jsonl(output / "checkpoints.jsonl")[0]
    assert set(checkpoint) == {"idx", "responses", "stage3_prompts", "status", "error", "prediction", "checkpoint_sha256"}
    assert len(checkpoint["responses"]) == 2 * rounds
    assert len(checkpoint["stage3_prompts"]) == rounds
    assert checkpoint["prediction"] == (EMPTY if rounds == 1 else POSITIVE)
    assert read_jsonl(output / "predictions.jsonl")[0]["prediction"] == checkpoint["prediction"]
    for position, messages in enumerate(client.messages):
        assert len(messages) == 3
        assert [item["role"] for item in messages] == ["system", "user", "user"]
        assert messages[0] == client.messages[0][0]
        if position == 0:
            assert "Baseline reason." in messages[1]["content"]
        else:
            assert "Baseline reason." not in messages[1]["content"]
        assert "<score from Stage 2>" not in "".join(item["content"] for item in messages)
        new = messages[-1]["content"]
        assert new.count("Return only") == 1
        assert "Target sentence:" not in new
        assert "Review the preceding conversation" not in new
        assert "TRFs" not in new
        if position % 2 == 1:
            number = position // 2 + 1
            assert new == checkpoint["stage3_prompts"][number - 1]
            workspace = messages[1]["content"]
            prefix = messages[0]["content"]
            assert 'Pseudo-label: ["SQL", "SQL"]' in prefix
            for example_id in (1, 2):
                item = {"example_id": example_id, "reason": f'Round {number}: "example {example_id}".\nUseful.',
                        "score": (number + example_id) % 5 + 1}
                assert json.dumps(item, ensure_ascii=False, sort_keys=True) in workspace
    assert all(p == {"temperature": 0.0, "max_tokens": 4096} for p in client.parameters)
    manifest = load_json(output.parent / "manifest.json")
    n = 2 * rounds
    expected_usage = {key: value * n for key, value in FAKE_USAGE.items()}
    assert manifest["usage_all_attempts"] == expected_usage
    assert len(manifest["usage_requests"]) == n
    assert all(set(item) == {"idx", "round", "stage", "usage"} and item["usage"] == FAKE_USAGE
               for item in manifest["usage_requests"])
    monkeypatch.setattr(reflection_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Completed resume"))
    assert not runner.run(resume_args())["has_errors"]
    resumed = load_json(output.parent / "manifest.json")
    assert resumed["usage_all_attempts"] == expected_usage
    assert len(resumed["usage_requests"]) == n


@pytest.mark.parametrize("step,kind", [(step, kind) for step in range(1, 5)
                                      for kind in ("request", "format")])
def test_failure_resumes_exact_stage_and_never_falls_back(setup, step, kind):
    _, source = setup
    failure = RuntimeError("fake-secret failed") if kind == "request" else "bad format"
    client = ReflectionClient({step: failure})
    result = runner.run(args(source, "--reflection-rounds", "2"), client_factory=lambda **_: client)
    output = group(result)
    checkpoint = read_jsonl(output / "checkpoints.jsonl")[0]
    assert result["has_errors"] and checkpoint["status"] == kind + "_error"
    assert len(checkpoint["responses"]) == step - 1
    assert len(checkpoint["stage3_prompts"]) == step // 2
    assert checkpoint["prediction"] is None
    assert "bad format" not in str(checkpoint["responses"])
    assert "fake-secret" not in (output / "checkpoints.jsonl").read_text(encoding="utf-8")
    for path in source.rglob("*.json*"):
        path.unlink()
    retry = ReflectionClient()
    assert not runner.run(resume_args(), client_factory=lambda **_: retry)["has_errors"]
    assert retry.messages[0] == client.messages[-1]
    assert len(retry.messages) == 5 - step
    assert len(read_jsonl(output / "checkpoints.jsonl")[0]["responses"]) == 4


@pytest.mark.parametrize("position", [1, 2, 3, 4])
@pytest.mark.parametrize("after_commit", [False, True])
def test_checkpoint_commit_and_interrupted_projection(setup, monkeypatch, position, after_commit):
    _, source = setup
    write = checkpoint_log.append_jsonl

    def interrupt(path, event):
        if (event["round"] - 1) * 2 + int(event["stage"][-1]) - 1 == position:
            if after_commit:
                write(path, event)
            raise KeyboardInterrupt()
        write(path, event)

    monkeypatch.setattr(checkpoint_log, "append_jsonl", interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.run(args(source, "--reflection-rounds", "2"), client_factory=lambda **_: ReflectionClient())
    monkeypatch.setattr(checkpoint_log, "append_jsonl", write)
    retry = ReflectionClient()
    result = runner.run(resume_args(), client_factory=lambda **_: retry)
    assert not result["has_errors"]
    assert len(retry.messages) == 4 - position + (not after_commit)
    assert read_jsonl(group(result) / "predictions.jsonl")[0]["prediction"] == POSITIVE


def test_reflection_word_limit_stops_stage2_and_retries_same_round(setup):
    _, source = setup
    ratings = {"helpfulness": [
        {"example_id": 1, "score": 4, "reason": "word " * 16},
        {"example_id": 2, "score": 2, "reason": "word " * 17},
    ]}
    client = ReflectionClient({1: json.dumps(ratings)})
    result = runner.run(args(source), client_factory=lambda **_: client)
    output = group(result)
    assert len(client.messages) == 1
    assert "at most 16 words" in client.messages[0][-1]["content"]
    row = read_jsonl(output / "checkpoints.jsonl")[0]
    assert row["status"] == "format_error" and row["error"]["stage"] == "stage2"
    assert "example_id=2" in row["error"]["message"]
    assert not row["responses"] and not row["stage3_prompts"]
    failure = read_jsonl(output.parent / "failed_responses.jsonl")[0]
    assert json.loads(failure["raw_response"]) == ratings
    ratings["helpfulness"][1]["reason"] = "word " * 16
    retry = ReflectionClient({1: json.dumps(ratings)})
    assert not runner.run(resume_args(), client_factory=lambda **_: retry)["has_errors"]
    assert len(retry.messages) == 2 and retry.messages[0] == client.messages[0]


def test_reflection_rejects_long_baseline_and_checkpoint_reasons(setup):
    _, source = setup
    result = runner.run(args(source), preview=True)
    record = load_json(group(result).parent / "input_snapshot.json")["records"][0]
    assert record["max_reason_words"] == 16
    long_reason = " ".join(["word"] * 17)
    rating = json.dumps({"helpfulness": [
        {"example_id": i, "score": 3, "reason": long_reason} for i in (1, 2)
    ]})
    saved = deepcopy(record)
    saved["history"][-3]["content"] = rating
    with pytest.raises(ValueError, match="reason exceeds 16"):
        reflection.ReflectionState(saved, 1)
    checkpoint = {
        "idx": record["idx"], "responses": [rating],
        "stage3_prompts": [record["reflection_prompts"][0]["stage3"]],
        "status": "pending", "error": None, "prediction": None,
    }
    with pytest.raises(ValueError, match="reason exceeds 16"):
        reflection.ReflectionState(record, 1, checkpoint)
    record.pop("max_reason_words")
    with pytest.raises(ValueError, match="max_reason_words"):
        reflection.ReflectionState(record, 1, checkpoint)


@pytest.mark.parametrize("workspace,rounds", [((), 1), (("--reflection-workspace", "revision_focus"), 2)])
def test_stage3_retry_reads_saved_ratings_once_and_reuses_frozen_task(setup, monkeypatch, workspace, rounds):
    _, source = setup
    actions = {2 * rounds: RuntimeError("retry Stage 3")}
    if rounds > 1:
        actions[2] = '{"annotated_sentence":"Use SQL ."}'
    client = ReflectionClient(actions)
    opts = args(source, *workspace, "--reflection-rounds", str(rounds))
    result = runner.run(opts, client_factory=lambda **_: client)
    path = group(result) / "checkpoints.jsonl"
    rows = read_jsonl(path)
    assert rows[0]["error"]["stage"] == "stage3"
    counts = track_reflection_calls(monkeypatch, reflection, "parse_stage2")
    monkeypatch.setattr(reflection_runner, "freeze_prompts", lambda *a: pytest.fail("Repeated freezing"))
    retry = ReflectionClient()
    assert not runner.run(resume_args(), client_factory=lambda **_: retry)["has_errors"]
    assert retry.messages == [client.messages[-1]]
    assert retry.messages[0][1]["content"].count("reflection_memory:") == int(bool(workspace))
    assert retry.messages[0][-1]["content"].count("[Revision review]") == int(bool(workspace))
    assert counts["stage2"] == 1 and counts["messages"] == 1


def test_resume_preserves_historical_usage_and_updates_totals(setup):
    _, source = setup
    client = ReflectionClient({2: RuntimeError("retry Stage 3")})
    result = runner.run(args(source), client_factory=lambda **_: client)
    path = group(result).parent / "manifest.json"
    manifest = load_json(path)
    previous = manifest["usage_requests"]
    previous[0]["usage"].pop("cached_tokens")
    atomic_write_json(path, manifest)
    assert not runner.run(resume_args(), client_factory=lambda **_: ReflectionClient())["has_errors"]
    resumed = load_json(path)
    assert resumed["usage_requests"][:-1] == previous
    assert resumed["usage_all_attempts"] == {key: 2 * value for key, value in FAKE_USAGE.items()}


@pytest.mark.parametrize("damage", [
    "missing_digest", "missing_branch", "missing_provider", "missing_usage", "missing_cached_tokens",
    "missing_history", "missing_examples", "missing_error", "null_error", "text_error", "partial_error",
    "wrong_task", "damaged_ratings",
])
def test_resume_rejects_obsolete_or_partial_reflection_files(setup, monkeypatch, damage):
    _, source = setup
    client = ReflectionClient({2: RuntimeError("retry Stage 3")})
    result = runner.run(args(source), client_factory=lambda **_: client)
    root = group(result).parent
    if damage in ("missing_history", "missing_examples"):
        change_json(root / "input_snapshot.json", lambda snapshot:
                    snapshot["records"][0].pop(damage.removeprefix("missing_")))
    elif damage.endswith("_error") or damage in ("wrong_task", "damaged_ratings"):
        path = group(result) / "checkpoints.jsonl"
        rows = read_jsonl(path)
        if damage == "missing_error":
            rows[0].pop("error")
        elif damage == "wrong_task":
            rows[0]["stage3_prompts"][0] = "old dynamic task"
        elif damage == "damaged_ratings":
            rows[0]["responses"][0] = '{"helpfulness":[]}'
        else:
            rows[0]["error"] = {"null_error": None, "text_error": "failure",
                                "partial_error": {"message": "failure"}}[damage]
        atomic_write_jsonl(path, rows)
    else:
        manifest = load_json(root / "manifest.json")
        if damage == "missing_cached_tokens":
            manifest["usage_all_attempts"].pop("cached_tokens")
        else:
            manifest.pop({"missing_digest": "input_sha256", "missing_branch": "branch",
                          "missing_provider": "provider", "missing_usage": "usage_requests"}[damage])
        atomic_write_json(root / "manifest.json", manifest)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    monkeypatch.setattr(reflection_runner, "require_credentials", lambda *_: pytest.fail("Before calls"))
    with pytest.raises(ValueError):
        runner.run(resume_args())
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("schema", [None, 1])
def test_new_reflection_rejects_obsolete_source_layout(setup, schema):
    project, source = setup
    change_json(source / "manifest.json", lambda m: m.pop("vector_dimension") if schema is None
                else m.update(schema_version=schema))
    with pytest.raises(ValueError, match="vector_dimension" if schema is None else "schema_version"):
        runner.run(args(source), preview=True)
    assert not (project / "output/helpfulness_interaction/.previews/reflection").exists()


def test_only_required_parsing_and_no_replay_parsing(setup, monkeypatch):
    _, source = setup
    monkeypatch.setattr("common.inference_conversation.parse_adjudication", lambda *a: pytest.fail("Stage 1 parse"))
    counts = track_reflection_calls(monkeypatch, reflection, "parse_stage2")
    runner.run(args(source, "--reflection-rounds", "3"), client_factory=lambda **_: ReflectionClient())
    expected = {"stage2": 4, "saved_stage3": 1, "stage3": 3, "messages": 6}
    assert counts == expected
    monkeypatch.setattr(reflection_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Offline"))
    assert not runner.run(resume_args())["has_errors"]
    assert counts == expected


def test_zero_rounds_needs_only_baseline_and_no_credentials(setup, monkeypatch):
    _, source = setup
    (source / "process.jsonl").unlink()
    (source / "prompts.jsonl").unlink()
    (source / "prompts/records.json").unlink()
    monkeypatch.setattr(reflection_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Offline"))
    result = runner.run(args(source, "--reflection-rounds", "0"))
    record = load_json(group(result).parent / "input_snapshot.json")["records"][0]
    assert record["history"] == record["examples"] == record["reflection_prompts"] == []
    assert read_jsonl(group(result) / "predictions.jsonl")[0]["prediction"] == POSITIVE
    assert not runner.run(resume_args())["has_errors"]


def test_zero_examples_still_executes_both_stages(setup):
    _, source = setup
    save_source(source, demos=[])
    add_conversations(source)
    client = ReflectionClient()
    result = runner.run(args(source), client_factory=lambda **_: client)
    assert not result["has_errors"] and len(client.messages) == 2
    assert '"helpfulness": []' in client.messages[1][1]["content"]
    assert "No examples are available." in client.messages[1][0]["content"]
    assert "No examples are available." not in client.messages[1][2]["content"]


def test_failure_does_not_block_other_queries(setup):
    _, source = setup
    client = ReflectionClient({1: RuntimeError("first query fails")})
    result = runner.run(args(source, "--limit", "2"), client_factory=lambda **_: client)
    rows = read_jsonl(group(result) / "checkpoints.jsonl")
    assert [(r["idx"], r["status"]) for r in rows] == [(1, "request_error"), (3, "complete")]
    snapshot = {row["idx"]: row for row in load_json(group(result).parent / "input_snapshot.json")["records"]}
    assert f"Target sentence: {json.dumps(snapshot[1]['sentence'], ensure_ascii=False)}" in client.messages[0][0]["content"]
    assert f"Target sentence: {json.dumps(snapshot[3]['sentence'], ensure_ascii=False)}" in client.messages[1][0]["content"]
    assert len(client.messages) == 3


@pytest.mark.parametrize("workspace", [(), ("--reflection-workspace", "revision_focus")])
@pytest.mark.parametrize("all_invalid", [False, True])
def test_incomplete_sources_are_skipped_without_loading_their_conversations(setup, monkeypatch, all_invalid, workspace):
    _, source = setup
    invalid = {1, 3} if all_invalid else {3}
    statuses = read_jsonl(source / "statuses.jsonl")
    predictions = read_jsonl(source / "predictions.jsonl")
    for row in statuses:
        if row["idx"] in invalid:
            row["status"] = "format_error"
    for row in predictions:
        if row["idx"] in invalid:
            row["prediction"] = None
    atomic_write_jsonl(source / "statuses.jsonl", statuses)
    atomic_write_jsonl(source / "predictions.jsonl", predictions)
    for name in ("process.jsonl", "prompts.jsonl"):
        if all_invalid:
            (source / name).unlink()
        else:
            atomic_write_jsonl(source / name, [r for r in read_jsonl(source / name) if r["idx"] not in invalid])
    publish_results(source)
    if all_invalid:
        (source / "prompts/records.json").unlink()
        monkeypatch.setattr(reflection_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Nothing to reflect"))
    result = runner.run(args(source, "--limit", "2", *workspace), client_factory=lambda **_: ReflectionClient())
    assert not result["has_errors"]
    rows = read_jsonl(group(result) / "checkpoints.jsonl")
    assert all(row["status"] == "skipped_source_invalid" and row["prediction"] is None
               and row["responses"] == [] for row in rows if row["idx"] in invalid)


def test_source_pseudo_spans_are_not_reaudited(setup):
    _, source = setup
    rows = read_jsonl(source / "process.jsonl")
    for row in rows:
        for demo in row["retrieval"]["demonstrations"]:
            demo["pseudo_annotation"].pop("has_skill")
            for span in demo["pseudo_annotation"]["spans"]:
                span.pop("start")
                span["end"] = -1
    atomic_write_jsonl(source / "process.jsonl", rows)
    publish_results(source)
    result = runner.run(args(source), client_factory=lambda **_: ReflectionClient())
    assert not result["has_errors"]


@pytest.mark.parametrize("key", ["mode", "branch", "provider", "input_sha256"])
def test_incomplete_source_is_rejected_by_both_modes(setup, key):
    _, source = setup
    change_json(source / "manifest.json", lambda m: m.pop(key))
    for options in [args(source), runner.parse_args([
        "--run-id", "sampling", "--helpfulness-run", str(source), "--limit", "1",
    ])]:
        with pytest.raises(ValueError, match="new run-id" if key in ("mode", "branch") else key):
            runner.run(options, preview=True)


@pytest.mark.parametrize("rounds", [0, 2])
def test_preview_is_offline_and_freezes_static_prompts(setup, monkeypatch, rounds):
    _, source = setup
    monkeypatch.setattr(reflection_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Preview"))
    result = runner.run(args(source, "--reflection-rounds", str(rounds)), preview=True)
    output = group(result)
    record = load_json(output.parent / "input_snapshot.json")["records"][0]
    assert len(record["reflection_prompts"]) == rounds
    checkpoint = read_jsonl(output / "checkpoints.jsonl")[0]
    assert checkpoint["responses"] == checkpoint["stage3_prompts"] == []
    assert checkpoint["prediction"] == (None if rounds else POSITIVE)
    with pytest.raises(ValueError, match="preview"):
        runner.run(resume_args(), preview=True)


def test_preview_cannot_be_promoted_to_a_formal_run(setup):
    project, source = setup
    preview = runner.run(args(source), preview=True)
    root = project / "output/helpfulness_interaction/reflection"
    shutil.copytree(group(preview).parent, root)
    with pytest.raises(ValueError, match="Preview"):
        runner.run(resume_args(), client_factory=lambda **_: pytest.fail("No calls"))


def test_missing_credentials_leaves_prepared_run_and_model_overrides(setup, monkeypatch):
    _, source = setup

    def missing(*_args, **_kwargs):
        raise ValueError("missing credentials")

    monkeypatch.setattr(reflection_runner, "require_credentials", missing)
    with pytest.raises(ValueError, match="credentials"):
        runner.run(args(source, "--model", "custom", "--max-tokens", "8192"))
    monkeypatch.setattr(reflection_runner, "require_credentials", lambda *_args, **_kwargs: ("fake", "https://invalid.local"))
    client = ReflectionClient()
    result = runner.run(resume_args(), client_factory=lambda **_: client)
    settings = load_json(group(result).parent / "manifest.json")["settings"]
    assert settings["model"]["name"] == "custom"
    assert settings["reflection_rounds"] == 1
    assert client.parameters == [{"temperature": 0.0, "max_tokens": 8192}] * 2
    with pytest.raises(FileExistsError):
        runner.run(args(source))


@pytest.mark.parametrize("extra", [
    ["--reflection-rounds", "2"], ["--model", "changed"], ["--max-tokens", "1"],
    ["--limit", "2"], ["--helpfulness-run", "changed"], ["--variant", "multi_sample"],
    ["--samples", "2"], ["--temperature", "0.7"],
])
def test_resume_rejects_conflicting_execution_options(setup, extra):
    _, source = setup
    runner.run(args(source), client_factory=lambda **_: ReflectionClient())
    with pytest.raises(ValueError):
        runner.run(resume_args(*extra))


def test_resume_rejects_retired_iou_argument_at_parse_time():
    with pytest.raises(SystemExit):
        resume_args("--iou-threshold", "0.6")


@pytest.mark.parametrize("damage", ["duplicate", "missing", "position", "stage3_prompt", "prediction"])
def test_unusable_checkpoints_fail_before_credentials(setup, monkeypatch, damage):
    _, source = setup
    result = runner.run(args(source), client_factory=lambda **_: ReflectionClient())
    path = group(result) / "checkpoints.jsonl"
    rows = read_jsonl(path)
    if damage == "duplicate":
        rows.append(rows[0])
    elif damage == "missing":
        rows = []
    elif damage == "position":
        rows[0]["responses"].append("extra response")
    elif damage == "stage3_prompt":
        rows[0]["stage3_prompts"] = []
    else:
        rows[0]["prediction"] = None
    atomic_write_jsonl(path, rows)
    monkeypatch.setattr(reflection_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Before credentials"))
    with pytest.raises(ValueError):
        runner.run(resume_args())


@pytest.mark.parametrize("changed", [False, True])
def test_resume_reuses_saved_prefix_and_committed_stages(setup, monkeypatch, changed):
    _, source = setup
    client = ReflectionClient({2: RuntimeError("retry Stage 3")})
    result = runner.run(args(source), client_factory=lambda **_: client)
    if changed:
        monkeypatch.setattr(reflection, "build_reflection_prefix", lambda *_: pytest.fail("Unexpected re-render"))
        change_json(group(result).parent / "input_snapshot.json", lambda data:
                    data["records"][0]["reflection_prompts"][0].update(stage3="Changed snapshot task"))
    retry = ReflectionClient()
    assert not runner.run(resume_args(), client_factory=lambda **_: retry)["has_errors"]
    assert retry.messages == [client.messages[-1]]
    monkeypatch.setattr(reflection_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Completed resume"))
    assert not runner.run(resume_args())["has_errors"]


@pytest.mark.parametrize("resume", [False, True])
def test_reflection_entry_rejects_invalid_run_id_before_io(setup, resume):
    _, source = setup
    options = resume_args("--run-id", "../outside") if resume else args(source, "--run-id", "../outside")
    with pytest.raises(ValueError, match="run-id"):
        runner.run(options)


@pytest.mark.parametrize("extra", [
    ["--reflection-rounds", "-1"], ["--reflection-rounds", "1.5"], ["--samples", "2"],
    ["--temperature", "0"], ["--iou-threshold", "0.5"], ["--scope", "both"],
    ["--reaggregate-from", "some-run"],
])
def test_invalid_cli_combinations(setup, extra):
    _, source = setup
    with pytest.raises(SystemExit):
        args(source, *extra)


def test_powershell_forwards_reflection_zero_and_resume(setup, tmp_path):
    _, source = setup
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        pytest.skip("PowerShell is unavailable")
    capture, output = tmp_path / "capture.ps1", tmp_path / "arguments.json"
    capture.write_text("$args | ConvertTo-Json -Compress | Set-Content -LiteralPath '"
                       + str(output).replace("'", "''") + "'\n$global:LASTEXITCODE = 0\n", encoding="utf-8")
    script = PROJECT_ROOT / "scripts/helpfulness_interaction/run.ps1"
    base = [shell, "-NoProfile", "-NonInteractive", "-File", str(script),
            "-RunId", "reflection", "-PythonExecutable", str(capture)]
    for flags in (["-Variant", "self_reflection", "-HelpfulnessRun", str(source),
                   "-ReflectionRounds", "0", "-Workers", "4", "-ReflectionWorkspace", "revision_focus"],
                  ["-Resume", "-Workers", "2"]):
        result = subprocess.run(base + flags, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr
        parsed = runner.parse_args(json.loads(output.read_text(encoding="utf-8-sig"))[1:])
        if "-Resume" in flags:
            assert parsed.resume and parsed.workers == 2 and parsed.reflection_workspace is None
        else:
            assert parsed.variant == "self_reflection" and parsed.reflection_rounds == 0
            assert parsed.workers == 4 and parsed.reflection_workspace == "revision_focus"
    for conflict in (["-Variant", "multi_sample", "-Resume"], ["-ReaggregateFrom", "samples"]):
        result = subprocess.run(base + conflict + ["-ReflectionWorkspace", "latest"],
                                capture_output=True, check=False)
        assert result.returncode != 0 and b"ReflectionWorkspace" in result.stderr


def test_preview_reads_changed_published_prompt(setup):
    _, source = setup
    path = source / "prompts/records.json"
    rows = load_json(path)
    next(r for r in rows if r["idx"] == 1)["prompts"]["stage3"] += "modified"
    atomic_write_json(path, rows)
    result = runner.run(args(source), preview=True)
    record = load_json(group(result).parent / "input_snapshot.json")["records"][0]
    assert record["history"][-2]["content"].endswith("modified")


def test_preview_applies_verified_query_update(setup):
    _, source = setup
    path = source / "prompts/records.json"
    rows = load_json(path)
    row = next(r for r in rows if r["idx"] == 1)
    decision = row["query_decision"]
    row["query_decision"] = {"status": "abstained", "spans": []}
    row["prompts"]["stage1"] = "Awaiting annotation"
    atomic_write_json(path, rows)
    change_json(source / "manifest.json", lambda m: m.update(input_sha256=sha256_json(inference_inputs(rows))))
    publish_results(source)
    manifest = load_json(source / "manifest.json")
    update = {"idx": 1, "sentence": row["sentence"], "decision": decision, "valid_votes": 5,
              "origin": "repair", "stage1": "Updated consensus"}
    manifest["query_updates"] = {"1": bind_checkpoint(update, manifest["config_sha256"], "query_update")}
    atomic_write_json(source / "manifest.json", manifest)
    (source / "prompts.jsonl").unlink()
    result = runner.run(args(source), preview=True)
    record = load_json(group(result).parent / "input_snapshot.json")["records"][0]
    assert record["history"][0]["content"] == "Updated consensus\n\n" + row["prompts"]["stage2"]


@pytest.mark.parametrize("field", ["sentence", "retrieval"])
def test_preview_rejects_changed_baseline_inputs(setup, field):
    project, source = setup
    path = source / "prompts/records.json"
    rows = load_json(path)
    row = next(r for r in rows if r["idx"] == 1)
    if field == "sentence":
        row["sentence"] += "modified"
    else:
        row["retrieval"]["demonstrations"].clear()
    atomic_write_json(path, rows)
    with pytest.raises(ValueError, match="Baseline queries or retrieval evidence changed"):
        runner.run(args(source), preview=True)
    assert not (project / "output/helpfulness_interaction/.previews/reflection").exists()


def test_prompt_sentence_must_match_published_prediction(setup):
    _, source = setup
    path = source / "predictions.jsonl"
    rows = read_jsonl(path)
    next(r for r in rows if r["idx"] == 1)["sentence"] = "Use Python ."
    atomic_write_jsonl(path, rows)
    publish_results(source)
    with pytest.raises(ValueError, match="Helpfulness prompt sentence differs idx=1"):
        runner.run(args(source), preview=True)


@pytest.mark.parametrize("limit", [0, -1])
def test_prepare_rejects_nonpositive_limit(setup, limit):
    project, source = setup
    options = args(source)
    options.limit = limit
    with pytest.raises(ValueError, match="--limit must be positive"):
        reflection_runner.prepare(options, project, preview=True)


def test_reflection_workspace_rejects_extra_stage3_fields():
    from common.reflection_state import _stage3_payload
    valid = {"annotated_sentence": "Use <skill>SQL</skill> ."}
    assert _stage3_payload(json.dumps(valid)) == valid
    assert _stage3_payload(json.dumps({**valid, "has_skill": True})) is None


def test_changed_rating_key_order_allows_pending_reflection(setup, monkeypatch):
    from common import reflection_state
    _, source = setup
    api = ReflectionClient({2: RuntimeError("retry")})
    result = runner.run(args(source), client_factory=lambda **_: api)
    root = Path(result["run_root"])
    before = (root / "input_snapshot.json").read_bytes()
    monkeypatch.setattr(reflection_state, "workspace_line",
                        lambda stage, payload: f"{stage}: {json.dumps(payload, ensure_ascii=False)}")
    retry = ReflectionClient()
    assert not runner.run(resume_args(), client_factory=lambda **_: retry)["has_errors"]
    assert len(retry.messages) == 1
    assert retry.messages[0][-1] == api.messages[-1][-1]
    assert (root / "input_snapshot.json").read_bytes() == before


@pytest.mark.parametrize("workspace", ["latest", "revision_focus"])
def test_resume_and_fusion_check_the_same_frozen_workspace(setup, workspace):
    from common import revision_prompts
    from common.run_contract import checkpoint_identity, revision_config
    from fusion_agent import sources as fusion

    from tests.test_trf_interaction import source_fixture

    project, source = setup
    opts = args(source, "--reflection-workspace", workspace, "--reflection-rounds", "1")
    root = group(runner.run(opts, client_factory=lambda **_: ReflectionClient())).parent
    path, frozen_path = root / "manifest.json", root / "input_snapshot.json"
    original, snapshot = load_json(path), load_json(frozen_path)
    pair = project / "pair.json"
    atomic_write_json(pair, {"trf": str(source_fixture(project / "parents")["trf"]), "helpfulness": str(root)})
    assert fusion.freeze_sources(project, pair, limit=1)[0]["records"]

    def rejected(message):
        with pytest.raises(ValueError, match=message):
            runner.run(resume_args(), client_factory=lambda **_: pytest.fail("unexpected client"))
        with pytest.raises(ValueError, match=message):
            fusion.freeze_sources(project, pair)

    for field in ("reflection_workspace", "revision_memory"):
        damaged = deepcopy(original)
        if field in damaged["settings"]:
            del damaged["settings"][field]
        else:
            damaged["settings"][field] = revision_config()
        damaged["config_sha256"] = checkpoint_identity(damaged)
        atomic_write_json(path, damaged)
        rejected("revision_memory" if workspace == "latest" and field == "revision_memory" else "reflection workspace")
    atomic_write_json(path, original)
    pack = revision_prompts.freeze_revision_pack()
    if workspace == "revision_focus":
        pack["version"] = 1
    atomic_write_json(frozen_path, {**snapshot, "revision_prompt_pack": pack})
    rejected("revision prompt pack")
