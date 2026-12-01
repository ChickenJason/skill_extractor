"""Reflection behavior and minimal durable checkpoints, with no online calls."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from tests.test_trf_interaction import (
    Client, fixture, load_json, read_jsonl, atomic_write_jsonl, mutate_json,
    mark_source_pending, raw, args as mixed_args,
)
from common.io_utils import atomic_write_json
from common.qwen_client import QwenRequestError
from trf_interaction import runner, reflection
from trf_interaction import AskQwen_interaction as calls


def reflection_args(roots, *extra):
    return runner.parse_args(["--run-id", "experiment", "--variant", "self_reflection",
                              "--trf-run", str(roots["trf"]), "--limit", "1", *extra])


def resume_args(*extra):
    return runner.parse_args(["--run-id", "experiment", "--resume", *extra])


class ReflectionClient(Client):
    def chat(self, messages, **kwargs):
        self.messages.append(deepcopy(messages))
        self.parameters.append(kwargs)
        action = self.actions.get(len(self.messages))
        if isinstance(action, BaseException):
            raise action
        if action is not None:
            return raw(action)
        stage = ((len(messages) - 7) // 2) % 3
        return raw(['{"has_skill":true,"skills":["SQL"]}', '{"trfs":["analysis"]}',
                    messages[5]["content"]][stage])


def group_path(result):
    return Path(result.get("run_root", result.get("preview_root"))) / "self_reflection_all"


@pytest.mark.parametrize("rounds", [0, 1, 3])
def test_minimal_outputs_complete_history_and_last_round(fixture, monkeypatch, rounds):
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
    for i, messages in enumerate(client.messages):
        assert len(messages) == 7 + 2 * i
        assert messages[:6] == frozen["trf_history"]
        if i:
            assert messages[:-2] == client.messages[i - 1]
        assert "Peer reason" not in messages[-1]["content"]
    checkpoint = read_jsonl(group / "checkpoints.jsonl")[0]
    assert len(checkpoint["responses"]) == 3 * rounds
    assert checkpoint["prediction"]["has_skill"] == (rounds != 1)
    assert read_jsonl(group / "predictions.jsonl")[0]["prediction"] == checkpoint["prediction"]
    assert set(checkpoint) == {"idx", "responses", "status", "error", "prediction"}
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Completed resume"))
    assert runner.run(resume_args())["status"] == "completed"


@pytest.mark.parametrize("failure_step", range(1, 7))
@pytest.mark.parametrize("kind", ["request", "format"])
def test_failure_resumes_exact_stage_without_failed_history(fixture, failure_step, kind):
    if kind == "format" and failure_step % 3:
        pytest.skip("Only Stage 3 parses JSON")
    _, roots = fixture
    failure = (QwenRequestError("fake-secret failed", attempts=2, retriable=True)
               if kind == "request" else '{"annotated_sentence":"rewritten"}')
    client = ReflectionClient({failure_step: failure})
    result = runner.run(reflection_args(roots, "--reflection-rounds", "2"), client_factory=lambda **_: client)
    group = group_path(result)
    assert result["has_errors"]
    checkpoint = read_jsonl(group / "checkpoints.jsonl")[0]
    assert len(checkpoint["responses"]) == failure_step - 1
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
    write = reflection.atomic_write_jsonl
    def interrupted(path, rows):
        write(path, rows)
        if path.name == "checkpoints.jsonl" and len(rows[0]["responses"]) == persisted:
            raise KeyboardInterrupt()
    monkeypatch.setattr(reflection, "atomic_write_jsonl", interrupted)
    with pytest.raises(KeyboardInterrupt):
        runner.run(reflection_args(roots, "--reflection-rounds", "2"), client_factory=lambda **_: ReflectionClient())
    monkeypatch.setattr(reflection, "atomic_write_jsonl", write)
    retry = ReflectionClient()
    result = runner.run(resume_args(), client_factory=lambda **_: retry)
    assert len(retry.messages) == 6 - persisted
    assert not result["has_errors"]
    assert read_jsonl(group_path(result) / "predictions.jsonl")[0]["prediction"] is not None


def test_interruption_before_checkpoint_retries_uncommitted_step(fixture, monkeypatch):
    _, roots = fixture
    write = reflection.atomic_write_jsonl
    def interrupted(path, rows):
        if path.name == "checkpoints.jsonl" and len(rows[0]["responses"]) == 2:
            raise KeyboardInterrupt()
        write(path, rows)
    monkeypatch.setattr(reflection, "atomic_write_jsonl", interrupted)
    with pytest.raises(KeyboardInterrupt):
        runner.run(reflection_args(roots), client_factory=lambda **_: ReflectionClient())
    monkeypatch.setattr(reflection, "atomic_write_jsonl", write)
    retry = ReflectionClient()
    runner.run(resume_args(), client_factory=lambda **_: retry)
    assert [len(m) for m in retry.messages] == [9, 11]


def test_failure_does_not_block_other_queries_and_preliminary_text_is_opaque(fixture):
    _, roots = fixture
    client = ReflectionClient({1: QwenRequestError("failure", attempts=1, retriable=True),
                               2: "Unstructured assessment", 3: "Unstructured TRFs"})
    result = runner.run(reflection_args(roots, "--limit", "2"), client_factory=lambda **_: client)
    rows = read_jsonl(group_path(result) / "checkpoints.jsonl")
    assert [r["status"] for r in rows] == ["request_error", "complete"]
    assert rows[1]["responses"][:2] == ["Unstructured assessment", "Unstructured TRFs"]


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
    result = runner.run(reflection_args(roots, "--helpfulness-run", "does-not-exist"),
                        client_factory=lambda **_: ReflectionClient())
    assert not result["has_errors"]


def test_stage3_parsed_once_and_never_again_on_resume(fixture, monkeypatch):
    _, roots = fixture
    original = calls.parse_response_with_reconstruction
    seen = []
    def parse(*args):
        seen.append(args)
        return original(*args)
    monkeypatch.setattr(calls, "parse_response_with_reconstruction", parse)
    runner.run(reflection_args(roots, "--reflection-rounds", "2"), client_factory=lambda **_: ReflectionClient())
    assert len(seen) == 2
    monkeypatch.setattr(calls, "parse_response_with_reconstruction", lambda *a: pytest.fail("No replay parsing"))
    runner.run(resume_args())


@pytest.mark.parametrize("rounds", [0, 2])
def test_preview_freezes_prompts_without_calls_or_statistics(fixture, monkeypatch, rounds):
    _, roots = fixture
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Offline"))
    result = runner.run(reflection_args(roots, "--reflection-rounds", str(rounds)), preview=True)
    group = group_path(result)
    record = load_json(group.parent / "input_snapshot.json")["records"][0]
    assert len(record["reflection_prompts"]) == rounds
    assert read_jsonl(group / "checkpoints.jsonl")[0]["responses"] == []
    for prompts in record["reflection_prompts"]:
        for prompt in prompts.values():
            assert prompt.count("Target sentence:") == prompt.count("Return only") == 1
        assert 'Example 1: "SQL and SQL"' in prompts["stage2"]


@pytest.mark.parametrize("extra", [
    ["--reflection-rounds", "2"], ["--scope", "disagree"], ["--model", "changed"],
    ["--max-tokens", "1"], ["--limit", "2"], ["--trf-run", "changed"],
])
def test_resume_rejects_changed_execution_settings(fixture, extra):
    _, roots = fixture
    runner.run(reflection_args(roots), client_factory=lambda **_: ReflectionClient())
    with pytest.raises(ValueError, match="conflicts"):
        runner.run(resume_args(*extra))


@pytest.mark.parametrize("damage", ["missing_query", "position", "truncated"])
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
    else:
        path.write_text('{"idx":', encoding="utf-8")
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Before calls"))
    with pytest.raises(ValueError):
        runner.run(resume_args())


@pytest.mark.parametrize("variant", ["self_reflection", "all"])
@pytest.mark.parametrize("case", ["old_format", "missing_checkpoint"])
def test_resume_requires_new_format_and_never_reads_old_logs(fixture, monkeypatch, variant, case):
    _, roots = fixture
    options = (reflection_args(roots) if variant == "self_reflection"
               else mixed_args(roots, "--scope", "all", "--limit", "1"))
    result = runner.run(options, client_factory=lambda **_: Client())
    root = Path(result["run_root"])
    group = root / "self_reflection_all"
    old_log = group / "attempts.jsonl"
    old_log.write_text("Old log must not be read or converted", encoding="utf-8")
    if case == "old_format":
        manifest = load_json(root / "manifest.json")
        if variant == "self_reflection":
            manifest.pop("mode")
            manifest.pop("reflection_version")
            manifest["prompt_version"] = "skill-trf-interaction-v5-concise-reflection"
        else:
            manifest.pop("reflection_checkpoint_version")
        atomic_write_json(root / "manifest.json", manifest)
        expected = "Unsupported reflection checkpoint format"
    else:
        (group / "checkpoints.jsonl").unlink()
        expected = "Missing reflection checkpoint"
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Before calls"))
    with pytest.raises(ValueError, match=expected):
        runner.run(resume_args())
    assert old_log.read_text(encoding="utf-8") == "Old log must not be read or converted"
    if case == "missing_checkpoint":
        assert not (group / "checkpoints.jsonl").exists()


def test_mixed_mode_reports_reflection_failure_without_reflection_statistics(fixture):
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
                                    "-ReflectionRounds", "0"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    cli = json.loads(output.read_text(encoding="utf-8-sig"))
    parsed = runner.parse_args(cli[1:])
    assert parsed.reflection_rounds == 0 and parsed.helpfulness_run is None
    result = subprocess.run(base + ["-Resume"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    cli = json.loads(output.read_text(encoding="utf-8-sig"))
    assert runner.parse_args(cli[1:]).resume
    for extra in (["-Variant", "self_check"], ["-Variant", "self_reflection", "-TrfRun", str(roots["trf"]),
                                               "-ReflectionRounds", "-1"]):
        result = subprocess.run(base + extra, capture_output=True, text=True)
        assert result.returncode != 0
