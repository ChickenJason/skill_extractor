"""Offline Helpfulness reflection, frozen dialogue and exact-stage recovery."""

from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from tests.test_helpfulness_sampling import (
    setup as sampling_setup, save_source, change_json, POSITIVE, EMPTY, PROJECT_ROOT,
)
from common.io_utils import atomic_write_json, atomic_write_jsonl, load_json, read_jsonl
from helpfulness_inference.core import build_stage3_prompt
from helpfulness_interaction import runner, reflection, reflection_runner
from trf_interaction import AskQwen_interaction as calls


def add_conversations(source):
    records = load_json(source / "prompts/records.json")
    processes, prompts = [], []
    for record in records:
        ratings = {"helpfulness": [
            {"example_id": item["example_id"], "score": 1, "reason": "Baseline reason."}
            for item in record["example_id_map"]
        ]}
        actual = {**record["prompts"], "stage1": record["prompts"]["stage1"] + f"\nSource idx={record['idx']}",
                  "stage3": build_stage3_prompt(record, record["retrieval"], ratings)}
        prompts.append({"idx": record["idx"], "prompts": actual})
        processes.append({
            "idx": record["idx"], "retrieval": deepcopy(record["retrieval"]),
            "responses": {stage: {"content": content} for stage, content in zip(reflection.STAGES, [
                "Baseline preliminary assessment.", json.dumps(ratings),
                '{"annotated_sentence":"Use <skill>SQL</skill> ."}',
            ])},
        })
    atomic_write_jsonl(source / "prompts.jsonl", prompts)
    atomic_write_jsonl(source / "process.jsonl", processes)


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


class ReflectionClient:
    def __init__(self, actions=None):
        self.actions = actions or {}
        self.messages, self.parameters = [], []

    def chat(self, messages, **kwargs):
        self.messages.append(deepcopy(messages))
        self.parameters.append(kwargs)
        action = self.actions.get(len(self.messages))
        if isinstance(action, BaseException):
            raise action
        if action is None:
            number, stage = divmod((len(messages) - 7) // 2, 3)
            number += 1
            if stage == 0:
                action = f"Unstructured preliminary assessment, round {number}."
            elif stage == 1:
                ids = [int(i) for i in re.findall(r"Example (\d+):", messages[-1]["content"])]
                action = json.dumps({"helpfulness": [
                    {"example_id": i, "score": (number + i) % 5 + 1,
                     "reason": f'Round {number}: "example {i}".\nUseful.'} for i in reversed(ids)
                ]})
            else:
                action = messages[5]["content"]
        return {"content": action}


@pytest.mark.parametrize("rounds", [0, 1, 3])
def test_full_history_dynamic_scores_last_round_and_minimal_outputs(setup, monkeypatch, rounds):
    _, source = setup
    client = ReflectionClient({3: '{"annotated_sentence":"Use SQL ."}'})
    if rounds == 0:
        monkeypatch.setattr(reflection_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Zero rounds"))
    result = runner.run(args(source, "--reflection-rounds", str(rounds)), client_factory=lambda **_: client)
    output = group(result)
    assert not result["has_errors"]
    assert {p.name for p in output.parent.iterdir()} == {"manifest.json", "input_snapshot.json", reflection.GROUP}
    assert {p.name for p in output.iterdir()} == {"checkpoints.jsonl", "predictions.jsonl", "statuses.jsonl"}
    assert len(client.messages) == 3 * rounds
    frozen = load_json(output.parent / "input_snapshot.json")["records"][0]
    checkpoint = read_jsonl(output / "checkpoints.jsonl")[0]
    assert set(checkpoint) == {"idx", "responses", "stage3_prompts", "status", "error", "prediction"}
    assert len(checkpoint["responses"]) == 3 * rounds
    assert len(checkpoint["stage3_prompts"]) == rounds
    assert checkpoint["prediction"] == (EMPTY if rounds == 1 else POSITIVE)
    assert read_jsonl(output / "predictions.jsonl")[0]["prediction"] == checkpoint["prediction"]
    for position, messages in enumerate(client.messages):
        assert len(messages) == 7 + 2 * position
        assert messages[:6] == frozen["history"]
        assert "Baseline reason." in messages[4]["content"]
        assert "<score from Stage 2>" not in messages[4]["content"]
        if position:
            assert messages[:-2] == client.messages[position - 1]
        new = messages[-1]["content"]
        assert new.count("Return only") == new.count("Target sentence:") == 1
        assert "TRFs" not in new
        if position % 3 == 2:
            number = position // 3 + 1
            assert new == checkpoint["stage3_prompts"][number - 1]
            assert f"Example 1 (helpfulness={(number + 1) % 5 + 1})" in new
            assert f"Example 2 (helpfulness={(number + 2) % 5 + 1})" in new
            assert new.index("Example 1") < new.index("Example 2")
            assert 'Pseudo-label: ["SQL", "SQL"]' in new
            assert json.dumps(f'Round {number}: "example 1".\nUseful.') in new
    assert all(p == {"temperature": 0.0, "max_tokens": 4096} for p in client.parameters)
    monkeypatch.setattr(reflection_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Completed resume"))
    assert not runner.run(resume_args())["has_errors"]


@pytest.mark.parametrize("step,kind", [(step, kind) for step in range(1, 7)
                                      for kind in ("request", "format")
                                      if kind == "request" or step % 3 != 1])
def test_failure_resumes_exact_stage_and_never_falls_back(setup, step, kind):
    _, source = setup
    failure = RuntimeError("fake-secret failed") if kind == "request" else "bad format"
    client = ReflectionClient({step: failure})
    result = runner.run(args(source, "--reflection-rounds", "2"), client_factory=lambda **_: client)
    output = group(result)
    checkpoint = read_jsonl(output / "checkpoints.jsonl")[0]
    assert result["has_errors"] and checkpoint["status"] == kind + "_error"
    assert len(checkpoint["responses"]) == step - 1
    assert len(checkpoint["stage3_prompts"]) == step // 3
    assert checkpoint["prediction"] is None
    assert "bad format" not in str(checkpoint["responses"])
    assert "fake-secret" not in (output / "checkpoints.jsonl").read_text(encoding="utf-8")
    for path in source.rglob("*.json*"):
        path.unlink()
    retry = ReflectionClient()
    assert not runner.run(resume_args(), client_factory=lambda **_: retry)["has_errors"]
    assert retry.messages[0] == client.messages[-1]
    assert len(retry.messages) == 7 - step
    assert len(read_jsonl(output / "checkpoints.jsonl")[0]["responses"]) == 6


@pytest.mark.parametrize("position", [1, 2, 3, 5, 6])
@pytest.mark.parametrize("after_commit", [False, True])
def test_checkpoint_commit_and_interrupted_projection(setup, monkeypatch, position, after_commit):
    _, source = setup
    write = reflection.atomic_write_jsonl

    def interrupt(path, rows):
        if path.name == "checkpoints.jsonl" and len(rows[0]["responses"]) == position:
            if after_commit:
                write(path, rows)
            raise KeyboardInterrupt()
        write(path, rows)

    monkeypatch.setattr(reflection, "atomic_write_jsonl", interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.run(args(source, "--reflection-rounds", "2"), client_factory=lambda **_: ReflectionClient())
    monkeypatch.setattr(reflection, "atomic_write_jsonl", write)
    retry = ReflectionClient()
    result = runner.run(resume_args(), client_factory=lambda **_: retry)
    assert not result["has_errors"]
    assert len(retry.messages) == 6 - position + (not after_commit)
    assert read_jsonl(group(result) / "predictions.jsonl")[0]["prediction"] == POSITIVE


@pytest.mark.parametrize("old_error", [None, "old error text", {"message": "failed"}])
def test_stage2_commit_reuses_actual_stage3_without_reparsing_or_rendering(setup, monkeypatch, old_error):
    _, source = setup
    client = ReflectionClient({3: RuntimeError("retry Stage 3")})
    result = runner.run(args(source), client_factory=lambda **_: client)
    path = group(result) / "checkpoints.jsonl"
    rows = read_jsonl(path)
    rows[0]["error"] = old_error
    atomic_write_jsonl(path, rows)
    monkeypatch.setattr(reflection, "parse_stage2", lambda *a: pytest.fail("Repeated Stage 2 parse"))
    monkeypatch.setattr(reflection, "render_examples", lambda *a: pytest.fail("Repeated rendering"))
    monkeypatch.setattr(reflection, "freeze_prompts", lambda *a: pytest.fail("Repeated freezing"))
    monkeypatch.setattr(reflection_runner, "freeze_prompts", lambda *a: pytest.fail("Repeated freezing"))
    retry = ReflectionClient()
    assert not runner.run(resume_args(), client_factory=lambda **_: retry)["has_errors"]
    assert retry.messages == [client.messages[-1]]


def test_only_required_parsing_and_no_replay_parsing(setup, monkeypatch):
    _, source = setup
    from helpfulness_inference import AskQwen_helpfulness
    monkeypatch.setattr(AskQwen_helpfulness, "parse_stage1", lambda *a: pytest.fail("Stage 1 parse"))
    counts = {"stage2": 0, "stage3": 0}
    parse2, parse3 = reflection.parse_stage2, calls.parse_response_with_reconstruction

    def stage2(*a):
        counts["stage2"] += 1
        return parse2(*a)

    def stage3(*a):
        counts["stage3"] += 1
        return parse3(*a)

    monkeypatch.setattr(reflection, "parse_stage2", stage2)
    monkeypatch.setattr(calls, "parse_response_with_reconstruction", stage3)
    runner.run(args(source, "--reflection-rounds", "2"), client_factory=lambda **_: ReflectionClient())
    assert counts == {"stage2": 2, "stage3": 2}
    monkeypatch.setattr(reflection, "parse_stage2", lambda *a: pytest.fail("Replay Stage 2"))
    monkeypatch.setattr(calls, "parse_response_with_reconstruction", lambda *a: pytest.fail("Replay Stage 3"))
    monkeypatch.setattr(reflection_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Offline"))
    assert not runner.run(resume_args())["has_errors"]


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


def test_zero_examples_still_executes_three_stages(setup):
    _, source = setup
    save_source(source, demos=[])
    add_conversations(source)
    client = ReflectionClient()
    result = runner.run(args(source), client_factory=lambda **_: client)
    assert not result["has_errors"] and len(client.messages) == 3
    assert '"helpfulness": []' in client.messages[2][-2]["content"]
    assert "No examples are available." in client.messages[2][-1]["content"]


def test_failure_does_not_block_other_queries(setup):
    _, source = setup
    client = ReflectionClient({1: RuntimeError("first query fails")})
    result = runner.run(args(source, "--limit", "2"), client_factory=lambda **_: client)
    rows = read_jsonl(group(result) / "checkpoints.jsonl")
    assert [(r["idx"], r["status"]) for r in rows] == [(1, "request_error"), (3, "complete")]
    assert "Source idx=1" in client.messages[0][0]["content"]
    assert "Source idx=3" in client.messages[1][0]["content"]
    assert len(client.messages) == 4


@pytest.mark.parametrize("all_invalid", [False, True])
def test_incomplete_sources_are_skipped_without_loading_their_conversations(setup, monkeypatch, all_invalid):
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
    if all_invalid:
        monkeypatch.setattr(reflection_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Nothing to reflect"))
    result = runner.run(args(source, "--limit", "2"), client_factory=lambda **_: ReflectionClient())
    assert not result["has_errors"]
    rows = read_jsonl(group(result) / "checkpoints.jsonl")
    assert all(row["status"] == "skipped_source_invalid" and row["prediction"] is None
               and row["responses"] == [] for row in rows if row["idx"] in invalid)


def test_source_metadata_and_pseudo_spans_are_not_reaudited(setup):
    _, source = setup
    (source / "prompts/records.json").unlink()  # Reflection uses actual prompts, not preview templates.
    rows = read_jsonl(source / "process.jsonl")
    for row in rows:
        row["prompt_version"] = "ignored per-query version"
        row["responses"]["stage2"]["content"] = "Opaque original response; never reparse."
        for demo in row["retrieval"]["demonstrations"]:
            demo["pseudo_annotation"].pop("has_skill")
            for span in demo["pseudo_annotation"]["spans"]:
                span.pop("start")
                span["end"] = -1
    atomic_write_jsonl(source / "process.jsonl", rows)
    result = runner.run(args(source), client_factory=lambda **_: ReflectionClient())
    assert not result["has_errors"]


@pytest.mark.parametrize("version", [None, "old-source-version"])
def test_source_version_restriction_only_applies_to_sampling(setup, version):
    project, source = setup

    def change_version(manifest):
        if version is None:
            manifest["compatibility"].pop("prompt_version")
        else:
            manifest["compatibility"]["prompt_version"] = version

    change_json(source / "manifest.json", change_version)
    client = ReflectionClient()
    result = runner.run(args(source), client_factory=lambda **_: client)
    assert not result["has_errors"] and len(client.messages) == 3
    sampling_args = runner.parse_args([
        "--run-id", "sampling", "--helpfulness-run", str(source), "--limit", "1",
    ])
    with pytest.raises(ValueError, match="source prompt version"):
        runner.run(sampling_args, preview=True)
    assert not (project / "output/helpfulness_interaction/.previews/sampling").exists()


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


def test_formal_resume_uses_checkpoints_without_preview_status_gate(setup):
    project, source = setup
    preview = runner.run(args(source), preview=True)
    root = project / "output/helpfulness_interaction/reflection"
    shutil.copytree(group(preview).parent, root)
    client = ReflectionClient()
    result = runner.run(resume_args(), client_factory=lambda **_: client)
    assert not result["has_errors"] and len(client.messages) == 3
    assert group(result).parent == root
    assert read_jsonl(group(result) / "predictions.jsonl")[0]["prediction"] == POSITIVE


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
    assert client.parameters == [{"temperature": 0.0, "max_tokens": 8192}] * 3
    with pytest.raises(FileExistsError):
        runner.run(args(source))


@pytest.mark.parametrize("extra", [
    ["--reflection-rounds", "2"], ["--model", "changed"], ["--max-tokens", "1"],
    ["--limit", "2"], ["--helpfulness-run", "changed"], ["--variant", "multi_sample"],
    ["--samples", "2"], ["--temperature", "0.7"], ["--iou-threshold", "0.6"],
])
def test_resume_rejects_conflicting_execution_options(setup, extra):
    _, source = setup
    runner.run(args(source), client_factory=lambda **_: ReflectionClient())
    with pytest.raises(ValueError):
        runner.run(resume_args(*extra))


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


@pytest.mark.parametrize("old_versions", [False, True])
def test_resume_ignores_version_labels_and_preserves_committed_stages(setup, monkeypatch, old_versions):
    _, source = setup
    client = ReflectionClient({3: RuntimeError("retry Stage 3")})
    result = runner.run(args(source), client_factory=lambda **_: client)
    path = group(result).parent / "manifest.json"
    versions = {key: "old-version" for key in ("reflection_version", "prompt_version", "parser_version")}
    assert versions.keys().isdisjoint(load_json(path))
    if old_versions:
        change_json(path, lambda m: m.update(versions))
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
    for flags in (["-Variant", "self_reflection", "-HelpfulnessRun", str(source), "-ReflectionRounds", "0"],
                  ["-Resume"]):
        result = subprocess.run(base + flags, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        parsed = runner.parse_args(json.loads(output.read_text(encoding="utf-8-sig"))[1:])
        assert parsed.resume if flags == ["-Resume"] else (
            parsed.variant == "self_reflection" and parsed.reflection_rounds == 0
        )
