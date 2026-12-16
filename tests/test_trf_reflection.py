"""Reflection behavior and minimal durable checkpoints, with no online calls."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
from unittest.mock import Mock

import pytest

from tests.run_fixtures import publish_results

from tests.test_trf_interaction import (
    Client, fixture, load_json, read_jsonl, atomic_write_jsonl, mutate_json,
    mark_source_pending, raw, args as mixed_args,
    rendered_reflection_stage, workspace_stage3_reply, remember_workspace_stage3, track_reflection_calls,
)
from common import checkpoint_log
from common.io_utils import atomic_write_json
from common.qwen_client import QwenRequestError
from trf_interaction import core as trf_core, runner, reflection


def reflection_args(roots, *extra):
    return runner.parse_args(["--run-id", "experiment", "--variant", "self_reflection",
                              "--trf-run", str(roots["trf"]), "--limit", "1", *extra])


def resume_args(*extra):
    return runner.parse_args(["--run-id", "experiment", "--resume", *extra])


class ReflectionClient(Client):
    def chat(self, messages, **kwargs):
        self.messages.append(deepcopy(messages))
        self.parameters.append(kwargs)
        remember_workspace_stage3(messages, self._baseline_stage3)
        action = self.actions.get(len(self.messages))
        if isinstance(action, BaseException):
            raise action
        if action is not None:
            return raw(action)
        stage = rendered_reflection_stage(messages)
        return raw(['{"has_skill":true,"skills":["SQL"]}', '{"trfs":["analysis"]}',
                    workspace_stage3_reply(messages, self._baseline_stage3)][stage])


def group_path(result):
    return Path(result.get("run_root", result.get("preview_root"))) / "self_reflection_all"


@pytest.mark.parametrize("rounds", [0, 1, 3])
def test_minimal_outputs_stable_prefix_and_last_round(fixture, monkeypatch, rounds):
    _, roots = fixture
    client = ReflectionClient({3: '{"annotated_sentence":"Use SQL ."}'})
    if not rounds:
        monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Zero rounds"))
    result = runner.run(reflection_args(roots, "--reflection-rounds", str(rounds)), client_factory=lambda **_: client)
    group = group_path(result)
    assert result["status"] == "completed" and not result["has_errors"]
    assert {p.name for p in group.parent.iterdir()} == {"manifest.json", "input_snapshot.json", "self_reflection_all"}
    assert {p.name for p in group.iterdir()} == {"checkpoints.jsonl", "predictions.jsonl", "statuses.jsonl"}
    assert len(client.messages) == 3 * rounds
    frozen = load_json(group.parent / "input_snapshot.json")["records"][0]
    roles = [item["role"] for item in client.messages[0]] if client.messages else []
    if client.messages:
        assert roles == ["system", "user", "user"]
        assert all(len(messages) == 3 for messages in client.messages)
        assert all(messages[0] == client.messages[0][0] for messages in client.messages)
        assert all(messages[-1]["content"] == frozen["reflection_prompts"][i // 3][
            ("stage1", "stage2", "stage3")[i % 3]
        ] for i, messages in enumerate(client.messages))
    for messages in client.messages:
        assert "Peer reason" not in "".join(item["content"] for item in messages)
    checkpoint = read_jsonl(group / "checkpoints.jsonl")[0]
    assert len(checkpoint["responses"]) == 3 * rounds
    assert checkpoint["prediction"]["has_skill"] == (rounds != 1)
    assert read_jsonl(group / "predictions.jsonl")[0]["prediction"] == checkpoint["prediction"]
    assert set(checkpoint) == {"idx", "responses", "stage3_prompts", "status", "error", "prediction", "checkpoint_sha256"}
    assert checkpoint["stage3_prompts"] == [row["stage3"] for row in frozen["reflection_prompts"]]
    manifest = load_json(group.parent / "manifest.json")
    n = 3 * rounds
    expected_usage = {
        "prompt_tokens": 2 * n, "completion_tokens": 3 * n,
        "total_tokens": 5 * n, "cached_tokens": 0,
    }
    assert manifest["usage_all_attempts"] == expected_usage
    assert len(manifest["usage_requests"]) == n
    assert all(set(item) == {"idx", "round", "stage", "usage"} and item["usage"]["cached_tokens"] == 0
               for item in manifest["usage_requests"])
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Completed resume"))
    assert runner.run(resume_args())["status"] == "completed"
    resumed = load_json(group.parent / "manifest.json")
    assert resumed["usage_all_attempts"] == expected_usage
    assert len(resumed["usage_requests"]) == n


@pytest.mark.parametrize("failure_step,kind", [
    (step, kind) for step in range(1, 7) for kind in ("request", "format")
    if kind == "request" or step % 3 != 1
])
def test_failure_resumes_exact_stage_without_failed_history(fixture, failure_step, kind):
    _, roots = fixture
    failure = (QwenRequestError("fake-secret failed", attempts=2, retriable=True)
               if kind == "request" else '{"annotated_sentence":"rewritten"}')
    client = ReflectionClient({failure_step: failure})
    result = runner.run(reflection_args(roots, "--reflection-rounds", "2"), client_factory=lambda **_: client)
    group = group_path(result)
    assert result["has_errors"]
    checkpoint = read_jsonl(group / "checkpoints.jsonl")[0]
    assert len(checkpoint["responses"]) == failure_step - 1
    assert len(checkpoint["stage3_prompts"]) == failure_step // 3
    assert checkpoint["error"]["stage"] == f"stage{1 + (failure_step - 1) % 3}"
    assert checkpoint["status"] == f"{kind}_error"
    assert checkpoint["prediction"] is None
    assert "fake-secret" not in (group / "checkpoints.jsonl").read_text(encoding="utf-8")
    assert "rewritten" not in json.dumps(checkpoint["responses"])
    (roots["trf"] / "manifest.json").unlink()
    (roots["trf"] / "process.jsonl").unlink()
    retry = ReflectionClient()
    resumed = runner.run(resume_args(), client_factory=lambda **_: retry)
    assert retry.messages[0] == client.messages[-1]
    assert len(retry.messages) == 7 - failure_step
    assert not resumed["has_errors"]
    assert len(read_jsonl(group / "checkpoints.jsonl")[0]["responses"]) == 6


@pytest.mark.parametrize("persisted", [1, 2, 3, 5, 6])
def test_checkpoint_commit_survives_interrupted_projection(fixture, monkeypatch, persisted):
    _, roots = fixture
    write = checkpoint_log.append_jsonl
    def interrupted(path, event):
        write(path, event)
        if (event["round"] - 1) * 3 + int(event["stage"][-1]) == persisted:
            raise KeyboardInterrupt()
    monkeypatch.setattr(checkpoint_log, "append_jsonl", interrupted)
    with pytest.raises(KeyboardInterrupt):
        runner.run(reflection_args(roots, "--reflection-rounds", "2"), client_factory=lambda **_: ReflectionClient())
    monkeypatch.setattr(checkpoint_log, "append_jsonl", write)
    retry = ReflectionClient()
    result = runner.run(resume_args(), client_factory=lambda **_: retry)
    assert len(retry.messages) == 6 - persisted
    assert not result["has_errors"]
    assert read_jsonl(group_path(result) / "predictions.jsonl")[0]["prediction"] is not None


def test_interruption_before_checkpoint_retries_uncommitted_step(fixture, monkeypatch):
    _, roots = fixture
    write = checkpoint_log.append_jsonl
    def interrupted(path, event):
        if (event["round"] - 1) * 3 + int(event["stage"][-1]) == 2:
            raise KeyboardInterrupt()
        write(path, event)
    monkeypatch.setattr(checkpoint_log, "append_jsonl", interrupted)
    with pytest.raises(KeyboardInterrupt):
        runner.run(reflection_args(roots), client_factory=lambda **_: ReflectionClient())
    monkeypatch.setattr(checkpoint_log, "append_jsonl", write)
    retry = ReflectionClient()
    runner.run(resume_args(), client_factory=lambda **_: retry)
    assert [len(m) for m in retry.messages] == [3, 3]


def test_failure_does_not_block_other_queries_and_stage1_is_advisory(fixture):
    _, roots = fixture
    client = ReflectionClient({1: QwenRequestError("failure", attempts=1, retriable=True),
                               2: "Unstructured assessment", 3: '{"trfs":[]}'})
    result = runner.run(reflection_args(roots, "--limit", "2"), client_factory=lambda **_: client)
    rows = read_jsonl(group_path(result) / "checkpoints.jsonl")
    assert [r["status"] for r in rows] == ["request_error", "complete"]
    assert rows[1]["responses"][:2] == ["Unstructured assessment", '{"trfs":[]}']
    assert "Unstructured assessment" not in client.messages[2][1]["content"]
    assert 'stage1: {"has_skill": false, "skills": []}' in client.messages[2][1]["content"]
    assert 'stage2: {"trfs": []}' in client.messages[3][1]["content"]


@pytest.mark.parametrize("variant", ["self_reflection", "all"])
def test_each_stage_sees_only_latest_valid_results_and_no_peer(fixture, variant):
    _, roots = fixture
    options = (reflection_args(roots, "--reflection-rounds", "2") if variant == "self_reflection"
               else mixed_args(roots, "--scope", "all", "--limit", "1", "--reflection-rounds", "2"))
    offset = 0 if variant == "self_reflection" else 2
    client = Client({
        offset + 1: '{"has_skill":true,"skills":["SQL"]}',
        offset + 2: '{"trfs":["new cue"]}',
        offset + 3: '{"annotated_sentence":"Use SQL ."}',
        offset + 4: '{"has_skill":false,"skills":["inconsistent"]}',
        offset + 5: '{"trfs":[]}',
        offset + 6: '{"annotated_sentence":"Use <skill>SQL</skill> ."}',
    })
    result = runner.run(options, client_factory=lambda **_: client)
    assert not result["has_errors"]
    calls = client.messages[offset:]
    assert len(calls) == 6
    prefix = calls[0][0]["content"]
    assert prefix.count('Target sentence: "Use SQL ."') == 1
    assert prefix.count('TRFs: ["skills"]') == 2 and "Peer reason" not in prefix
    initial, current = {"has_skill": False, "skills": []}, {"has_skill": True, "skills": ["SQL"]}
    baseline, revised = "Use <skill>SQL</skill> .", "Use SQL ."
    for i, messages in enumerate(calls):
        assert [m["role"] for m in messages] == ["system", "user", "user"]
        assert messages[0]["content"] == prefix
        workspace = dict(line.split(": ", 1) for line in messages[1]["content"].splitlines())
        assert {s: json.loads(value) for s, value in workspace.items()} == {
            "stage1": initial if i == 0 else current,
            "stage2": {"trfs": ["skills"] if i < 2 else ["new cue"] if i < 5 else []},
            "stage3": {"annotated_sentence": baseline if i < 3 else revised},
        }
        assert "Target sentence:" not in messages[2]["content"]
        assert "Example 1:" not in messages[2]["content"]
    assert read_jsonl(group_path(result) / "predictions.jsonl")[0]["prediction"]["has_skill"]


@pytest.mark.parametrize("content", [
    "plain text", "null", "[]", "{}", '{"trfs":null}', '{"trfs":"SQL"}',
    '{"trfs":[42]}', '{"trfs":[" "]}', '{"trfs":["SQL"],"extra":1}',
])
def test_invalid_stage2_cannot_reuse_baseline_trfs(fixture, content):
    _, roots = fixture
    client = ReflectionClient({2: content})
    result = runner.run(reflection_args(roots), client_factory=lambda **_: client)
    checkpoint = read_jsonl(group_path(result) / "checkpoints.jsonl")[0]
    assert result["has_errors"] and len(client.messages) == 2
    assert checkpoint["status"] == "format_error" and checkpoint["error"]["stage"] == "stage2"
    assert len(checkpoint["responses"]) == 1 and checkpoint["stage3_prompts"] == []
    assert checkpoint["prediction"] is None


def test_mixed_stage2_failure_resumes_same_task_without_repeating_evidence(fixture):
    _, roots = fixture
    client = Client({4: "no structured TRFs"})
    result = runner.run(mixed_args(roots, "--scope", "all", "--limit", "1"),
                        client_factory=lambda **_: client)
    assert result["has_errors"] and len(client.messages) == 4
    retry = Client()
    assert not runner.run(resume_args(), client_factory=lambda **_: retry)["has_errors"]
    assert len(retry.messages) == 2 and retry.messages[0] == client.messages[-1]
    manifest = load_json(group_path(result).parent / "manifest.json")
    assert [r["stage"] for r in manifest["reflection_usage"]["usage_requests"]] == [
        "stage1", "stage2", "stage3",
    ]


@pytest.mark.parametrize("case", ["zero", "invalid", "agreement"])
def test_no_scheduled_reflection_needs_no_history_or_client(fixture, monkeypatch, case):
    _, roots = fixture
    extra, group, status = [], "self_reflection_all", "complete"
    if case == "zero":
        extra = ["--reflection-rounds", "0"]
    elif case == "invalid":
        mark_source_pending(roots["trf"], {1})
        status = "skipped_source_invalid"
    else:
        extra = ["--scope", "disagree", "--helpfulness-run", str(roots["helpfulness"])]
        group, status = "self_reflection_disagree", "skipped_agreement"
    (roots["trf"] / "prompts/records.json").unlink()
    (roots["trf"] / "process.jsonl").unlink()
    monkeypatch.setattr(runner, "require_credentials", lambda *_: pytest.fail("No model needed"))
    result = runner.run(reflection_args(roots, *extra))
    checkpoint = read_jsonl(Path(result["run_root"]) / group / "checkpoints.jsonl")[0]
    assert checkpoint["status"] == status and checkpoint["responses"] == []
    assert checkpoint["prediction"] == read_jsonl(roots["trf"] / "predictions.jsonl")[0]["prediction"]
    assert runner.run(resume_args())["status"] == "completed"


def test_scope_freezes_original_disagreement_and_preserves_skipped_baselines(fixture):
    _, roots = fixture
    mark_source_pending(roots["helpfulness"], {1})
    client = ReflectionClient()
    result = runner.run(reflection_args(roots, "--limit", "7", "--scope", "both",
                                       "--helpfulness-run", str(roots["helpfulness"])), client_factory=lambda **_: client)
    root = Path(result["run_root"])
    for group, selected in (("self_reflection_all", [1, 2, 3, 4, 5, 7]),
                            ("self_reflection_disagree", [2, 3, 4])):
        rows = read_jsonl(root / group / "checkpoints.jsonl")
        assert [r["idx"] for r in rows if r["responses"]] == selected
    assert len(client.messages) == 27
    rows = read_jsonl(root / "self_reflection_disagree/predictions.jsonl")
    assert rows[0]["prediction"] is not None and rows[5]["prediction"] is None


@pytest.mark.parametrize("scope", ["both", "disagree"])
def test_parallel_groups_keep_separate_checkpoints_and_usage(fixture, scope):
    _, roots = fixture
    options = reflection_args(roots, "--scope", scope, "--workers", "3", "--limit", "2",
                              "--helpfulness-run", str(roots["helpfulness"]))
    result = runner.run(options, client_factory=lambda **_: ReflectionClient())
    assert not result["has_errors"]
    root = Path(result["run_root"])
    manifest = load_json(root / "manifest.json")
    usage = manifest["usage_requests"]
    expected = {"self_reflection_disagree": [2]}
    if scope == "both":
        expected["self_reflection_all"] = [1, 2]
        assert all("group" in entry for entry in usage)
    else:
        assert all("group" not in entry for entry in usage)
    assert manifest["performance"]["completed_tasks"] == sum(map(len, expected.values()))
    assert manifest["usage_all_attempts"]["total_tokens"] == 5 * len(usage)
    for group, indices in expected.items():
        rows = read_jsonl(root / group / "checkpoints.jsonl")
        assert [r["idx"] for r in rows if r["responses"]] == indices
        entries = [r for r in usage if r.get("group", group) == group]
        assert sorted((r["idx"], r["stage"]) for r in entries) == [
            (idx, stage) for idx in indices for stage in ("stage1", "stage2", "stage3")]


def test_unused_metadata_and_helpfulness_do_not_block_all_scope(fixture):
    _, roots = fixture
    mutate_json(roots["trf"] / "manifest.json", lambda x: x["compatibility"].pop("retrieval"))
    process = read_jsonl(roots["trf"] / "process.jsonl")
    for row in process:
        row.pop("parsed")
        row["retrieval"].pop("nearest")
        for demo in row["retrieval"]["demonstrations"]:
            demo.pop("consistency")
    atomic_write_jsonl(roots["trf"] / "process.jsonl", process)
    publish_results(roots["trf"])
    result = runner.run(reflection_args(roots, "--helpfulness-run", "does-not-exist"),
                        client_factory=lambda **_: ReflectionClient())
    assert not result["has_errors"]


@pytest.mark.parametrize("mixed", [False, True])
def test_incremental_workspace_and_no_checkpoint_reload_on_new_run(fixture, monkeypatch, mixed):
    _, roots = fixture
    counts = track_reflection_calls(monkeypatch, reflection, "_stage2_payload")
    load = Mock(wraps=reflection.load_groups)
    monkeypatch.setattr(reflection, "load_groups", load)
    options = (mixed_args(roots, "--scope", "all", "--limit", "1", "--reflection-rounds", "3")
               if mixed else reflection_args(roots, "--reflection-rounds", "3"))
    assert not runner.run(options, client_factory=lambda **_: Client())["has_errors"]
    load.assert_not_called()
    # Nine live messages and a single offline message-layout check per invocation.
    expected = dict(stage1=4, stage2=4, saved_stage3=1, stage3=3, messages=10)
    assert counts == expected
    assert not runner.run(resume_args())["has_errors"]
    load.assert_called_once()
    expected["messages"] += 1
    assert counts == expected


def test_resume_uses_latest_valid_assessment_after_unstructured_replies(fixture, monkeypatch):
    _, roots = fixture
    client = ReflectionClient({
        1: '{"has_skill":true,"skills":["SQL"]}',
        4: "unstructured",
        7: '{"has_skill":false,"skills":["inconsistent"]}',
        8: RuntimeError("retry Stage 2"),
    })
    result = runner.run(reflection_args(roots, "--reflection-rounds", "3"), client_factory=lambda **_: client)
    assert result["has_errors"]
    counts = track_reflection_calls(monkeypatch, reflection, "_stage2_payload")
    retry = ReflectionClient()
    assert not runner.run(resume_args(), client_factory=lambda **_: retry)["has_errors"]
    assert retry.messages[0] == client.messages[-1]
    assert 'stage1: {"has_skill": true, "skills": ["SQL"]}' in retry.messages[0][1]["content"]
    # Only Stage 1 needs to look back past the latest reply.
    assert counts == dict(stage1=3, stage2=2, saved_stage3=1, stage3=1, messages=3)


@pytest.mark.parametrize("rounds", [0, 2])
@pytest.mark.parametrize("mixed", [False, True])
def test_preview_freezes_prompts_without_calls_or_statistics(fixture, monkeypatch, rounds, mixed):
    _, roots = fixture
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Offline"))
    monkeypatch.setattr(reflection, "load_groups", lambda *a: pytest.fail("Reloaded new checkpoints"))
    options = (mixed_args(roots, "--scope", "all", "--limit", "1", "--reflection-rounds", str(rounds))
               if mixed else reflection_args(roots, "--reflection-rounds", str(rounds)))
    result = runner.run(options, preview=True)
    group = group_path(result)
    record = load_json(group.parent / "input_snapshot.json")["records"][0]
    assert len(record["reflection_prompts"]) == rounds
    assert read_jsonl(group / "checkpoints.jsonl")[0]["responses"] == []
    prefix = record["reflection_prefix"]
    if rounds:
        assert 'Example 1: "SQL and SQL"' in prefix
        assert "Target sentence:" in prefix
        assert "do not review a full preceding conversation" in prefix
    for prompts in record["reflection_prompts"]:
        for prompt in prompts.values():
            assert prompt.count("Return only") == 1
            assert "Target sentence:" not in prompt
            assert "Review the preceding conversation" not in prompt
            assert 'Example 1: "SQL and SQL"' not in prompt


@pytest.mark.parametrize("extra", [
    ["--reflection-rounds", "2"], ["--scope", "disagree"], ["--model", "changed"],
    ["--max-tokens", "1"], ["--limit", "2"], ["--trf-run", "changed"],
])
def test_resume_rejects_changed_execution_settings(fixture, extra):
    _, roots = fixture
    runner.run(reflection_args(roots), client_factory=lambda **_: ReflectionClient())
    with pytest.raises(ValueError, match="conflicts"):
        runner.run(resume_args(*extra))


@pytest.mark.parametrize("damage", ["missing_query", "position", "truncated", "missing_task", "wrong_task"])
def test_unusable_checkpoints_rejected_before_calls(fixture, monkeypatch, damage):
    _, roots = fixture
    result = runner.run(reflection_args(roots), client_factory=lambda **_: ReflectionClient())
    path = group_path(result) / "checkpoints.jsonl"
    rows = read_jsonl(path)
    if damage == "missing_query":
        atomic_write_jsonl(path, [])
    elif damage == "position":
        rows[0]["responses"].append("extra")
        atomic_write_jsonl(path, rows)
    elif damage in ("missing_task", "wrong_task"):
        rows[0]["stage3_prompts"] = [] if damage == "missing_task" else ["other task"]
        atomic_write_jsonl(path, rows)
    else:
        path.write_text('{"idx":', encoding="utf-8")
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Before calls"))
    with pytest.raises(ValueError):
        runner.run(resume_args())


@pytest.mark.parametrize("variant", ["self_reflection", "all"])
@pytest.mark.parametrize("case", ["old_format", "obsolete_checkpoint", "missing_checkpoint"])
def test_resume_requires_new_format_and_never_reads_old_logs(fixture, monkeypatch, variant, case):
    _, roots = fixture
    options = (reflection_args(roots) if variant == "self_reflection"
               else mixed_args(roots, "--scope", "all", "--limit", "1"))
    result = runner.run(options, client_factory=lambda **_: Client())
    root = Path(result["run_root"])
    group = root / "self_reflection_all"
    old_log = group / "attempts.jsonl"
    old_log.write_text("Old log must not be read or converted", encoding="utf-8")
    if case == "obsolete_checkpoint":
        manifest = load_json(root / "manifest.json")
        if variant == "self_reflection":
            manifest["reflection_version"] = 1
        else:
            manifest["reflection_checkpoint_version"] = 1
        atomic_write_json(root / "manifest.json", manifest)
        expected = "Incompatible|Invalid run mode"
    elif case == "old_format":
        manifest = load_json(root / "manifest.json")
        if variant == "self_reflection":
            manifest.pop("mode")
            manifest.pop("reflection_version")
        else:
            manifest.pop("reflection_checkpoint_version")
        atomic_write_json(root / "manifest.json", manifest)
        expected = "Incompatible|Invalid run mode"
    else:
        (group / "checkpoints.jsonl").unlink()
        expected = "Missing reflection checkpoint"
    before = {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Before calls"))
    with pytest.raises(ValueError, match=expected):
        runner.run(resume_args())
    assert before == {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
    assert old_log.read_text(encoding="utf-8") == "Old log must not be read or converted"
    if case == "missing_checkpoint":
        assert not (group / "checkpoints.jsonl").exists()


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("schema", [None, 1])
def test_new_reflection_rejects_obsolete_source_layout(fixture, mixed, schema):
    project, roots = fixture
    path = roots["trf"] / "manifest.json"
    manifest = load_json(path)
    if schema is None:
        manifest.pop("schema_version")
    else:
        manifest["schema_version"] = schema
    atomic_write_json(path, manifest)
    options = mixed_args(roots, "--scope", "all", "--limit", "1") if mixed else reflection_args(roots)
    with pytest.raises(ValueError, match="new run-id"):
        runner.run(options, preview=True)
    assert not (project / "output/trf_interaction/.previews/experiment").exists()


@pytest.mark.parametrize("mixed", [False, True])
def test_resume_appends_usage_without_revalidating_or_modifying_history(fixture, mixed):
    _, roots = fixture
    options = mixed_args(roots, "--scope", "all", "--limit", "1") if mixed else reflection_args(roots)
    client = Client({4 if mixed else 2: RuntimeError("interrupted")})
    result = runner.run(options, client_factory=lambda **_: client)
    path = group_path(result).parent / "manifest.json"
    manifest = load_json(path)
    usage = manifest["reflection_usage"] if mixed else manifest
    original = usage["usage_requests"][0]
    original["usage"].pop("cached_tokens")
    atomic_write_json(path, manifest)
    retry = Client()
    assert not runner.run(resume_args(), client_factory=lambda **_: retry)["has_errors"]
    assert len(retry.messages) == 2 and retry.messages[0] == client.messages[-1]
    manifest = load_json(path)
    usage = manifest["reflection_usage"] if mixed else manifest
    assert len(usage["usage_requests"]) == 3 and usage["usage_requests"][0] == original
    assert usage["usage_all_attempts"]["total_tokens"] == 15


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("damage", [
    "provider", "usage", "totals", "history", "missing_error", "text_error", "partial_error",
])
def test_resume_rejects_incomplete_formats_without_normalizing_files(fixture, monkeypatch, mixed, damage):
    _, roots = fixture
    options = mixed_args(roots, "--scope", "all", "--limit", "1") if mixed else reflection_args(roots)
    client = Client({4 if mixed else 2: RuntimeError("test failure")})
    result = runner.run(options, client_factory=lambda **_: client)
    group = group_path(result)
    root = group.parent
    if damage == "history":
        snapshot = load_json(root / "input_snapshot.json")
        row = snapshot["records"][0]
        history = row.pop("trf_history")
        if not mixed:
            row["trf"]["responses"] = {stage: history[2 * i + 1] for i, stage in enumerate(trf_core.STAGES)}
        atomic_write_json(root / "input_snapshot.json", snapshot)
    elif damage.endswith("error"):
        rows = read_jsonl(group / "checkpoints.jsonl")
        if damage == "missing_error":
            rows[0].pop("error")
        else:
            rows[0]["error"] = "failure" if damage == "text_error" else {"message": "failure"}
        atomic_write_jsonl(group / "checkpoints.jsonl", rows)
    else:
        manifest = load_json(root / "manifest.json")
        usage = manifest["reflection_usage"] if mixed else manifest
        if damage == "provider":
            manifest["provider"].pop("resolved")
        elif damage == "usage":
            manifest.pop("reflection_usage" if mixed else "usage_requests")
        elif damage == "totals":
            usage["usage_all_attempts"].pop("cached_tokens")
        atomic_write_json(root / "manifest.json", manifest)
    before = {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
    monkeypatch.setattr(runner, "require_credentials", lambda *_: pytest.fail("Before calls"))
    with pytest.raises(ValueError):
        runner.run(resume_args())
    assert before == {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}


def test_damaged_stage2_checkpoint_cannot_resume_with_stale_cues(fixture, monkeypatch):
    _, roots = fixture
    client = ReflectionClient({3: RuntimeError("interrupted")})
    result = runner.run(reflection_args(roots), client_factory=lambda **_: client)
    path = group_path(result) / "checkpoints.jsonl"
    rows = read_jsonl(path)
    rows[0]["responses"][1] = '{"trfs":[false]}'
    # Exercise semantic validation even when the file has a valid identity.
    from common.run_contract import bind_checkpoint
    rows[0].pop("checkpoint_sha256")
    identity = load_json(path.parents[1] / "manifest.json")["config_sha256"]
    rows[0] = bind_checkpoint(rows[0], identity, path.parent.name)
    atomic_write_jsonl(path, rows)
    before = path.read_bytes()
    monkeypatch.setattr(runner, "require_credentials", lambda *_: pytest.fail("Before calls"))
    with pytest.raises(ValueError, match="Invalid saved Stage 2"):
        runner.run(resume_args())
    assert path.read_bytes() == before


def test_mixed_mode_tracks_reflection_usage_separately_from_evidence(fixture):
    _, roots = fixture
    # One target: evidence calls 1 and 2, reflection starts with call 3.
    client = Client({3: QwenRequestError("failed", attempts=1, retriable=True)})
    result = runner.run(mixed_args(roots, "--scope", "all", "--limit", "1"), client_factory=lambda **_: client)
    assert result["has_errors"] and result["logical_calls_all_attempts"] == 2
    root = Path(result["run_root"])
    assert load_json(root / "manifest.json")["status"] == "completed_with_errors"
    assert set(result["groups"]) == {"evidence_all", "evidence_answer_all"}
    retry = Client()
    assert not runner.run(resume_args(), client_factory=lambda **_: retry)["has_errors"]
    assert len(retry.messages) == 3
    usage = load_json(root / "manifest.json")["reflection_usage"]
    assert len(usage["usage_requests"]) == 3 and usage["usage_all_attempts"]["total_tokens"] == 15


def test_missing_credentials_leaves_resumable_prepared_run(fixture, monkeypatch):
    _, roots = fixture
    def missing(*_args, **_kwargs):
        raise ValueError("missing credentials")
    monkeypatch.setattr(runner, "require_credentials", missing)
    with pytest.raises(ValueError, match="credentials"):
        runner.run(reflection_args(roots))
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: ("fake-secret", "https://invalid.local"))
    assert not runner.run(resume_args(), client_factory=lambda **_: ReflectionClient())["has_errors"]


@pytest.mark.parametrize("extra", [
    ["--reflection-rounds", "-1"], ["--reflection-rounds", "1.5"],
    ["--scope", "disagree"], ["--scope", "both"], ["--variant", "all"],
    ["--variant", "evidence"], ["--variant", "evidence_answer"], ["--variant", "self_check"],
])
def test_invalid_cli_combinations(fixture, extra):
    _, roots = fixture
    with pytest.raises(SystemExit):
        reflection_args(roots, *extra)



def test_powershell_forwards_zero_and_resume_flags(fixture, tmp_path):
    _, roots = fixture
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        pytest.skip("PowerShell is unavailable")
    script = Path(__file__).resolve().parents[1] / "scripts/trf_interaction/run.ps1"
    # A temporary executable captures arguments without starting an online run.
    capture = tmp_path / "capture.ps1"
    output = tmp_path / "captured.json"
    capture.write_text("$args | ConvertTo-Json -Compress | Set-Content -LiteralPath '"
                       + str(output).replace("'", "''") + "'\n$global:LASTEXITCODE = 0\n", encoding="utf-8")
    base = [shell, "-NoProfile", "-NonInteractive", "-File", str(script), "-RunId", "capture",
            "-PythonExecutable", str(capture)]
    result = subprocess.run(base + ["-Variant", "self_reflection", "-TrfRun", str(roots["trf"]),
                                    "-ReflectionRounds", "0", "-Workers", "4"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    cli = json.loads(output.read_text(encoding="utf-8-sig"))
    parsed = runner.parse_args(cli[1:])
    assert parsed.reflection_rounds == 0 and parsed.helpfulness_run is None and parsed.workers == 4
    result = subprocess.run(base + ["-Resume", "-Workers", "2"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    cli = json.loads(output.read_text(encoding="utf-8-sig"))
    parsed = runner.parse_args(cli[1:])
    assert parsed.resume and parsed.workers == 2
    for extra in (["-Variant", "self_check"], ["-Variant", "self_reflection", "-TrfRun", str(roots["trf"]),
                                               "-ReflectionRounds", "-1"]):
        result = subprocess.run(base + extra, capture_output=True, text=True)
        assert result.returncode != 0
