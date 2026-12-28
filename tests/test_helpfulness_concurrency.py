"""Helpfulness runner integration, no network or production writes."""

import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
from threading import Barrier, Event, get_ident

import pytest

from tests.run_fixtures import comparable_bytes

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "code"))
from common.sampling_lifecycle import GROUP
from common.inference_outputs import RESULT_FILE_NAMES
from common.io_utils import load_json, read_jsonl
from common.qwen_client import QwenRequestError
from helpfulness_inference import runner as inference
from common import checkpoint_log
from helpfulness_interaction import runner, sampling_runner
from tests import test_demo_helpfulness as baseline
from tests import test_helpfulness_sampling as sampling


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / "source"
    sampling.save_source(root)
    monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sampling_runner, "require_credentials",
                        lambda *_: ("secret", "https://invalid.local"))
    return root


def test_out_of_order_inference_and_resume_with_different_workers(tmp_path, monkeypatch):
    paths = baseline.SharedRetrievalTests().make_fixture(tmp_path)
    sentences = {4: "Use SQL", 5: "Learn SQL", 6: "Study SQL"}
    baseline.write_json(paths["query_input"],
                        [{"idx": i, "sentence": s} for i, s in sentences.items()])
    paths["query_embeddings"].write_bytes(pickle.dumps({i: [3., 0.] for i in sentences}))
    monkeypatch.setattr(inference, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(inference, "require_credentials", lambda *_: ("secret", "https://invalid"))
    argv = ["--run-id", "base"]
    for key, path in paths.items():
        flag = {"demo_input": "example-set", "query_input": "test-set"}.get(key, key.replace("_", "-"))
        argv.extend(["--" + flag, str(path)])
    released = Event()
    original = inference.append_jsonl
    caller = get_ident()

    def append(path, attempt):
        assert get_ident() == caller
        original(path, attempt)
        if attempt["idx"] == 5:
            released.set()

    monkeypatch.setattr(inference, "append_jsonl", append)

    class Client:
        def __init__(self, **kwargs):
            self.owner = get_ident()

        def chat(self, messages, **kwargs):
            assert self.owner == get_ident()
            sentence = json.loads(messages[0]["content"].split("Target sentence: ")[1])
            if len(messages) == 1:
                if sentence == "Use SQL":
                    assert released.wait(5)
                if sentence == "Study SQL":
                    raise QwenRequestError("secret", attempts=3, retriable=True)
                content = {"has_skill": True, "skills": ["SQL"]}
            elif len(messages) == 3:
                content = {"helpfulness": [{"example_id": i, "score": i, "reason": sentence}
                                            for i in (1, 2)]}
            else:
                assert all(item["reason"] == sentence for item in
                           json.loads(messages[3]["content"])["helpfulness"])
                assert messages[4]["content"].endswith(f'Target sentence: "{sentence}"')
                assert "Reason:" not in messages[4]["content"]
                content = {"annotated_sentence": sentence.replace("SQL", "<skill>SQL</skill>")}
            return {"content": json.dumps(content), "usage": {"total_tokens": 7}}

    result = inference.run(inference.parse_args([*argv, "--workers", "2"]), client_factory=Client)
    root = Path(result["run_root"])
    assert result["statuses"] == {"complete": 2, "request_error": 1}
    assert read_jsonl(root / "attempts.jsonl")[0]["idx"] == 5
    assert "secret" not in (root / "attempts.jsonl").read_text()
    for name in RESULT_FILE_NAMES:
        assert [r["idx"] for r in read_jsonl(root / name)] == [4, 5, 6]
    stats = load_json(root / "manifest.json")["performance"]
    assert (stats["workers"], stats["completed_tasks"], stats["failed_tasks"]) == (2, 2, 1)
    assert stats["total_tokens"] == 42 and stats["retry_count"] == 2

    retry = baseline.FakeClient([
        '{"has_skill":true,"skills":["SQL"]}',
        '{"helpfulness":[{"example_id":1,"score":1,"reason":"A"},'
        '{"example_id":2,"score":2,"reason":"B"}]}',
        '{"annotated_sentence":"Study <skill>SQL</skill>"}',
    ])
    resumed = inference.run(inference.parse_args([*argv, "--resume"]),
                            client_factory=lambda **_: retry)
    assert resumed["statuses"] == {"complete": 3}
    assert resumed["usage_all_attempts"]["total_tokens"] == 57
    assert len(retry.histories) == 3
    manifest = load_json(root / "manifest.json")
    assert manifest["performance"]["workers"] == 1
    assert manifest["performance"]["total_tokens"] == 15
    assert "workers" not in manifest["settings"]


def test_sampling_stable_order_independent_histories_and_offline_revoting(source, monkeypatch):
    caller = get_ident()
    clients = []
    barrier = Barrier(4, timeout=5)
    original = checkpoint_log.append_jsonl

    def save(path, row):
        assert get_ident() == caller
        original(path, row)

    class Client(sampling.FakeClient):
        def __init__(self, **kwargs):
            super().__init__()
            clients.append(self)

        def chat(self, messages, **kwargs):
            if not self.messages:
                barrier.wait()
            return super().chat(messages, **kwargs)

    monkeypatch.setattr(checkpoint_log, "append_jsonl", save)
    result = runner.run(sampling.args(source, "--samples", "5", "--limit", "2", "--workers", "4"),
                        client_factory=Client)
    assert not result["has_errors"]
    group = sampling.group(result)
    states = read_jsonl(group / "checkpoints.jsonl")
    assert [(r["idx"], r["sample_id"]) for r in states] == [
        (i, n) for i in (1, 3) for n in range(1, 6)
    ]
    assert all(set(r) == {"idx", "sample_id", "status", "prediction", "error", "checkpoint_sha256", "round_id"} for r in states)
    assert len(clients) == 4
    for client in clients:
        assert [len(m) for m in client.messages] == [1, 3, 5] * client.sample_number
        for n in range(client.sample_number):
            first, second, third = client.messages[3*n:3*n+3]
            assert first == second[:1] and second == third[:3]
            assert f"Sample {n+1}:" in third[3]["content"]
            assert "Sample " not in third[4]["content"]
    manifest = load_json(group.parent / "manifest.json")
    assert "workers" not in manifest["settings"]
    assert manifest["performance"]["total_tokens"] == 210
    assert manifest["performance"]["completed_tasks"] == 10
    revote = runner.run(runner.parse_args(["--run-id", "revote", "--reaggregate-from",
                                            str(group.parent)]))
    serial = runner.run(sampling.args(source, "--run-id", "serial", "--limit", "2"),
                        client_factory=lambda **_: sampling.FakeClient())
    for filename in ("predictions.jsonl", "statuses.jsonl", "checkpoints.jsonl", "voting_audit.jsonl"):
        expected = comparable_bytes(group / filename)
        assert comparable_bytes(sampling.group(revote) / filename) == expected
        assert comparable_bytes(sampling.group(serial) / filename) == expected


def test_retry_waits_for_all_failed_slots_before_republishing(source, monkeypatch):
    result = runner.run(sampling.args(source, "--samples", "3"), client_factory=lambda **_:
                        sampling.FakeClient({1: TimeoutError("x"), 2: TimeoutError("y")}))
    group = sampling.group(result)
    assert read_jsonl(group / "predictions.jsonl")[0]["prediction"] == sampling.POSITIVE
    saved = checkpoint_log.append_jsonl
    old = read_jsonl(group / "checkpoints.jsonl")[2]
    commits = []

    def save(path, row):
        assert read_jsonl(group / "predictions.jsonl")[0]["prediction"] is None
        assert read_jsonl(group / "statuses.jsonl")[0]["status"] == "pending"
        assert row["sample_id"] in (1, 2) and row["status"] == "complete"
        assert read_jsonl(group / "checkpoints.jsonl")[2] == old
        saved(path, row)
        commits.append(row["sample_id"])

    monkeypatch.setattr(checkpoint_log, "append_jsonl", save)
    retry = runner.run(sampling.resume_args("--workers", "2"),
                       client_factory=lambda **_: sampling.FakeClient())
    assert not retry["has_errors"]
    assert sorted(commits) == [1, 2]
    assert read_jsonl(group / "checkpoints.jsonl")[2] == old
    stats = load_json(group.parent / "manifest.json")["performance"]
    assert stats["completed_tasks"] == 2 and stats["failed_tasks"] == 0
    assert read_jsonl(group / "predictions.jsonl")[0]["prediction"] == sampling.POSITIVE


def test_preview_no_client_and_reject_workers_for_offline_voting(source, monkeypatch):
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_: pytest.fail("online"))
    result = runner.run(sampling.args(source, "--workers", "4"), preview=True)
    assert result["status"] == "preview"
    with pytest.raises(SystemExit):
        runner.parse_args(["--run-id", "bad", "--workers", "1", "--reaggregate-from", str(source)])
    for value in ("0", "-1", "1.2"):
        with pytest.raises(SystemExit):
            sampling.args(source, "--workers", value)
        with pytest.raises(SystemExit):
            inference.parse_args(["--run-id", "bad", "--example-set", "a", "--test-set", "b",
                                  "--decisions", "c", "--workers", value])


def test_resume_without_credentials_preserves_published_vote(source, monkeypatch):
    result = runner.run(sampling.args(source, "--samples", "2"),
                        client_factory=lambda **_: sampling.FakeClient({1: TimeoutError("bad")}))
    group = sampling.group(result)
    original = {p: p.read_bytes() for p in group.glob("*.jsonl")}

    def missing(*args):
        raise ValueError("missing credentials")

    monkeypatch.setattr(sampling_runner, "require_credentials", missing)
    with pytest.raises(ValueError, match="missing credentials"):
        runner.run(sampling.resume_args("--workers", "2"))
    assert {p: p.read_bytes() for p in group.glob("*.jsonl")} == original


def test_out_of_order_samples_use_original_slot_and_recover_after_interruption(
        source, monkeypatch):
    # The third slot can only start once a worker from the first pair finishes.
    # Hold the other member of the pair until that third slot has been saved.
    first_pair = Barrier(2, timeout=5)
    third_saved = Event()
    save = checkpoint_log.append_jsonl
    order = []

    class Client(sampling.FakeClient):
        def chat(self, messages, **kwargs):
            if len(messages) == 1:
                if self.sample_number == 0:
                    if first_pair.wait() == 0:
                        assert third_saved.wait(5)
                        raise KeyboardInterrupt()
                else:
                    raise QwenRequestError("secret", attempts=2, retriable=True)
            return super().chat(messages, **kwargs)

    def save_and_release(path, row):
        if not order:
            initial = read_jsonl(path.parent / GROUP / "checkpoints.jsonl")
            order.append([slot["status"] for slot in initial])
        save(path, row)
        current = order[-1].copy()
        current[row["sample_id"] - 1] = row["status"]
        order.append(current)
        if row["sample_id"] == 3 and row["status"] == "request_error":
            third_saved.set()

    monkeypatch.setattr(checkpoint_log, "append_jsonl", save_and_release)
    with pytest.raises(KeyboardInterrupt):
        runner.run(sampling.args(source, "--samples", "3", "--workers", "2"),
                   client_factory=lambda **_: Client())
    initial, first, second = order
    assert initial == ["pending"] * 3
    assert sorted(first[:2]) == ["complete", "pending"] and first[2] == "pending"
    assert second == [*first[:2], "request_error"]
    root = source.parent / "output/helpfulness_interaction/sampling"
    assert read_jsonl(root / GROUP / "predictions.jsonl")[0]["prediction"] is None
    assert load_json(root / "manifest.json")["performance"]["retry_count"] == 1
    retry = sampling.FakeClient()
    result = runner.run(sampling.resume_args("--workers", "1"), client_factory=lambda **_: retry)
    assert not result["has_errors"] and retry.sample_number == 2
    assert read_jsonl(sampling.group(result) / "predictions.jsonl")[0]["prediction"] == sampling.POSITIVE


def test_powershell_passes_inference_workers(tmp_path):
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        pytest.skip("PowerShell unavailable")
    capture = tmp_path / "capture.ps1"
    capture.write_text("$args | ConvertTo-Json -Compress\n$global:LASTEXITCODE = 0\n")
    script = PROJECT_ROOT / "scripts/helpfulness_inference/run.ps1"
    command = [
        shell, "-NoProfile", "-NonInteractive", "-File", str(script), "-RunId", "test",
        "-ExampleSet", "a", "-TestSet", "b", "-Workers", "4", "-PythonExecutable", str(capture),
    ]
    missing = subprocess.run(command, capture_output=True, text=True)
    assert missing.returncode != 0 and "-Decisions" in missing.stderr
    result = subprocess.run([*command, "-Decisions", "c"], capture_output=True, text=True, check=True)
    parsed = inference.parse_args(json.loads(result.stdout)[1:])
    assert parsed.workers == 4 and parsed.decisions == "c"
