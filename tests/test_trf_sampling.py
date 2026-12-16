"""Independent sampling and compact sample-level recovery."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
from threading import Barrier, Event, get_ident
import pytest

from tests.run_fixtures import comparable_bytes, publish_results

from tests.test_trf_interaction import (
    fixture, raw, load_json, read_jsonl, atomic_write_jsonl, mutate_json, mark_source_pending,
)
from common import checkpoint_log
from common.sampling_lifecycle import GROUP
from common.io_utils import atomic_write_json
from common.qwen_client import QwenRequestError
from trf_interaction import runner, sampling_runner
from trf_inference import AskQwen_trf

POSITIVE = {"has_skill": True, "spans": [{"start": 4, "end": 7, "text": "SQL"}]}
EMPTY = {"has_skill": False, "spans": []}


@pytest.fixture
def sampling_fixture(fixture, monkeypatch):
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_args, **_kwargs: ("fake-secret", "https://invalid.local"))
    return fixture


def args(roots, *extra):
    return runner.parse_args(["--run-id", "sampling", "--variant", "multi_sample", "--limit", "1",
                              "--trf-run", str(roots["trf"]), *extra])


def resume_args(*extra):
    return runner.parse_args(["--run-id", "sampling", "--resume", *extra])


class SamplingClient:
    def __init__(self, actions=None):
        self.messages, self.parameters = [], []
        self.actions = actions or {}

    def chat(self, messages, **kwargs):
        self.messages.append(deepcopy(messages))
        self.parameters.append(kwargs)
        action = self.actions.get(len(self.messages))
        if isinstance(action, BaseException):
            raise action
        if action is not None:
            return raw(action)
        return raw({1: '{"has_skill":true,"skills":["SQL"]}', 3: '{"trfs":["skills"]}',
                    5: '{"annotated_sentence":"Use <skill>SQL</skill> ."}'}[len(messages)])


def output(result):
    return Path(result.get("run_root", result.get("preview_root"))) / GROUP


def test_four_workers_match_serial_and_offline_votes(sampling_fixture, monkeypatch):
    _, roots = sampling_fixture
    barrier = Barrier(4, timeout=5)
    clients, events = [], []
    caller = get_ident()
    save = checkpoint_log.append_jsonl

    def save_from_caller(path, row):
        assert get_ident() == caller
        save(path, row)

    class Client(SamplingClient):
        def __init__(self, **kwargs):
            super().__init__()
            self.owner = get_ident()
            clients.append(self)

        def chat(self, messages, **kwargs):
            assert self.owner == get_ident()
            if not self.messages:
                barrier.wait()
            return super().chat(messages, **kwargs)

    monkeypatch.setattr(checkpoint_log, "append_jsonl", save_from_caller)
    result = runner.run(args(roots, "--limit", "2", "--workers", "4"),
                        client_factory=Client, progress=events.append)
    assert not result["has_errors"]
    assert len(clients) == 4 and sum(len(c.messages) for c in clients) == 30
    for client in clients:
        for i in range(0, len(client.messages), 3):
            first, second, third = client.messages[i:i+3]
            assert [len(first), len(second), len(third)] == [1, 3, 5]
            assert first == second[:1] and second == third[:3]
    assert events[0].startswith("TRF sampling:") and "TRF sampling finished" in events[-1]
    assert any("10/10" in message and "ETA=" in message for message in events)
    group = output(result)
    manifest = load_json(group.parent / "manifest.json")
    assert "workers" not in manifest["settings"]
    stats = manifest["performance"]
    assert stats["workers"] == 4 and stats["completed_tasks"] == 10
    assert stats["stage_latency_ms"] == {"stage1": 5, "stage2": 5, "stage3": 5}
    assert stats["total_tokens"] == 150
    serial = runner.run(args(roots, "--limit", "2", "--run-id", "serial"),
                        client_factory=lambda **_: SamplingClient())
    revote = runner.run(runner.parse_args([
        "--run-id", "revote", "--reaggregate-from", result["run_root"],
    ]))
    for file in ("predictions.jsonl", "statuses.jsonl", "checkpoints.jsonl"):
        assert comparable_bytes(group / file) == comparable_bytes(output(serial) / file)
        assert comparable_bytes(group / file) == comparable_bytes(output(revote) / file)


def test_parallel_interruption_and_resume_preserve_slots(sampling_fixture, monkeypatch):
    project, roots = sampling_fixture
    first_pair = Barrier(2, timeout=5)
    third_saved = Event()
    save = checkpoint_log.append_jsonl

    class Client(SamplingClient):
        def chat(self, messages, **kwargs):
            # Hold one of the first two samples until the third has failed.
            if not self.messages:
                if first_pair.wait() == 0:
                    assert third_saved.wait(5)
                    raise KeyboardInterrupt()
            elif len(messages) == 1:
                raise QwenRequestError("fake-secret", attempts=3, retriable=True)
            return super().chat(messages, **kwargs)

    def save_and_release(path, row):
        save(path, row)
        if row["sample_id"] == 3 and row["status"] == "request_error":
            third_saved.set()

    monkeypatch.setattr(checkpoint_log, "append_jsonl", save_and_release)
    with pytest.raises(KeyboardInterrupt):
        runner.run(args(roots, "--samples", "3", "--workers", "2"),
                   client_factory=lambda **_: Client())
    root = project / "output/trf_interaction/sampling"
    group = root / GROUP
    before = read_jsonl(group / "checkpoints.jsonl")
    assert sorted(row["status"] for row in before[:2]) == ["complete", "pending"]
    assert before[2]["status"] == "request_error" and before[2]["sample_id"] == 3
    assert "fake-secret" not in str(before[2])
    assert read_jsonl(group / "predictions.jsonl")[0]["prediction"] is None
    assert load_json(root / "manifest.json")["performance"]["retry_count"] == 2
    mutate_json(root / "manifest.json", lambda m: m.pop("performance"))
    retry = SamplingClient()
    result = runner.run(resume_args("--workers", "1"), client_factory=lambda **_: retry)
    assert not result["has_errors"] and [len(m) for m in retry.messages] == [1, 3, 5] * 2
    after = read_jsonl(group / "checkpoints.jsonl")
    assert [row["sample_id"] for row in after] == [1, 2, 3]
    assert all(row["status"] == "complete" for row in after)
    assert read_jsonl(group / "predictions.jsonl")[0]["prediction"] == POSITIVE
    stats = load_json(root / "manifest.json")["performance"]
    assert stats["workers"] == 1 and stats["completed_tasks"] == 2
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_: pytest.fail("online"))
    runner.run(resume_args("--workers", "4"))
    assert load_json(root / "manifest.json")["performance"] == stats


def test_workers_rejected_for_mixed_evidence_and_offline_voting(sampling_fixture, monkeypatch):
    project, roots = sampling_fixture
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_: pytest.fail("online"))
    result = runner.run(args(roots, "--workers", "4"), preview=True)
    assert result["status"] == "preview"
    for mode in ("all", "evidence", "evidence_answer"):
        with pytest.raises(SystemExit):
            runner.parse_args(["--run-id", "bad", "--variant", mode, "--workers", "1",
                               "--trf-run", "trf", "--helpfulness-run", "help"])
    with pytest.raises(SystemExit):
        runner.parse_args(["--run-id", "bad", "--workers", "1", "--reaggregate-from", "old"])
    atomic_write_json(project / "output/trf_interaction/sampling/manifest.json",
                      {"mode": "trf_interaction", "settings": {"variant": "evidence"}})
    with pytest.raises(ValueError, match="workers"):
        runner.run(resume_args("--workers", "4"))


@pytest.mark.parametrize("count", [1, 2, 7])
def test_independent_histories_and_minimal_files(sampling_fixture, monkeypatch, count):
    _, roots = sampling_fixture
    client = SamplingClient()
    result = runner.run(args(roots, "--samples", str(count)), client_factory=lambda **_: client)
    group = output(result)
    assert not result["has_errors"]
    assert {p.name for p in group.parent.iterdir()} == {"manifest.json", "input_snapshot.json", GROUP}
    assert {p.name for p in group.iterdir()} == {"checkpoints.jsonl", "predictions.jsonl", "statuses.jsonl"}
    assert [len(m) for m in client.messages] == [1, 3, 5] * count
    for i in range(count):
        first, second, third = client.messages[3*i:3*i+3]
        assert second[:1] == first and third[:3] == second
    rows = read_jsonl(group / "checkpoints.jsonl")
    assert len(rows) == count
    assert all(set(r) == {"idx", "sample_id", "status", "prediction", "error", "checkpoint_sha256"} for r in rows)
    assert all(r["prediction"] == POSITIVE for r in rows)
    assert read_jsonl(group / "predictions.jsonl") == [{"idx": 1, "sentence": "Use SQL .", "prediction": POSITIVE}]
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Completed"))
    assert not runner.run(resume_args())["has_errors"]


def test_default_settings_and_one_success_over_failures(sampling_fixture):
    _, roots = sampling_fixture
    failure = QwenRequestError("fake-secret failed", attempts=1, retriable=True)
    client = SamplingClient({4: failure, 5: failure, 6: failure, 7: failure})
    result = runner.run(args(roots), client_factory=lambda **_: client)
    assert result["has_errors"]
    group = output(result)
    assert read_jsonl(group / "predictions.jsonl")[0]["prediction"] == POSITIVE
    assert all(p["temperature"] == 0.7 for p in client.parameters)
    assert "fake-secret" not in (group / "checkpoints.jsonl").read_text(encoding="utf-8")
    assert len(read_jsonl(group / "checkpoints.jsonl")) == 5


@pytest.mark.parametrize("failure_step,kind", [(1,"request"), (2,"request"), (3,"request"), (3,"format")])
def test_failed_sample_restarts_from_stage1_without_extra_votes(sampling_fixture, failure_step, kind):
    _, roots = sampling_fixture
    failure = QwenRequestError("failed", attempts=1, retriable=True) if kind == "request" else '{"annotated_sentence":"rewrite"}'
    client = SamplingClient({failure_step: failure})
    result = runner.run(args(roots, "--samples", "2"), client_factory=lambda **_: client)
    assert result["has_errors"]
    group = output(result)
    assert [r["status"] for r in read_jsonl(group / "checkpoints.jsonl")] == [kind+"_error", "complete"]
    (roots["trf"] / "manifest.json").unlink()
    retry = SamplingClient()
    assert not runner.run(resume_args(), client_factory=lambda **_: retry)["has_errors"]
    assert [len(m) for m in retry.messages] == [1,3,5]
    assert len(read_jsonl(group / "checkpoints.jsonl")) == 2


@pytest.mark.parametrize("persisted", [1,2,3])
@pytest.mark.parametrize("after_commit", [False,True])
def test_interrupted_checkpoint_recovery(sampling_fixture, monkeypatch, persisted, after_commit):
    _, roots = sampling_fixture
    save = checkpoint_log.append_jsonl
    def interrupt(path, row):
        if row["sample_id"] == persisted:
            if after_commit:
                save(path, row)
            raise KeyboardInterrupt()
        save(path, row)
    monkeypatch.setattr(checkpoint_log, "append_jsonl", interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.run(args(roots, "--samples", "3"), client_factory=lambda **_: SamplingClient())
    monkeypatch.setattr(checkpoint_log, "append_jsonl", save)
    retry = SamplingClient()
    result = runner.run(resume_args(), client_factory=lambda **_: retry)
    assert len(retry.messages) == 3 * (3 - persisted + (not after_commit))
    assert not result["has_errors"]


def test_only_completed_changed_query_is_aggregated(sampling_fixture, monkeypatch):
    _, roots = sampling_fixture
    seen = []
    vote = sampling_runner.vote_samples
    def tracked(rows, *a, **kw):
        seen.append((kw["idx"], [s["status"] for s in rows]))
        return vote(rows, *a, **kw)
    monkeypatch.setattr(sampling_runner, "vote_samples", tracked)
    runner.run(args(roots, "--samples", "3", "--limit", "2"), client_factory=lambda **_: SamplingClient())
    assert seen == [(1, ["complete"]*3), (2, ["complete"]*3)]


def test_parse_once_and_no_audit_calculation(sampling_fixture, monkeypatch):
    _, roots = sampling_fixture
    from self_annotator import consensus
    monkeypatch.setattr(consensus, "_uncertainty_record", lambda *a: pytest.fail("Audit computation"))
    parse = AskQwen_trf.parse_response_with_reconstruction
    seen = []
    def tracked(*a):
        seen.append(a)
        return parse(*a)
    monkeypatch.setattr(AskQwen_trf, "parse_response_with_reconstruction", tracked)
    runner.run(args(roots, "--samples", "2"), client_factory=lambda **_: SamplingClient())
    assert len(seen) == 2
    monkeypatch.setattr(AskQwen_trf, "parse_response_with_reconstruction", lambda *a: pytest.fail("Reparse"))
    assert not runner.run(resume_args())["has_errors"]


def test_pending_source_and_unused_metadata_do_not_block_sampling(sampling_fixture):
    _, roots = sampling_fixture
    mark_source_pending(roots["trf"], {1})
    (roots["trf"] / "process.jsonl").unlink()
    mutate_json(roots["trf"] / "manifest.json", lambda x: x["compatibility"].pop("retrieval"))
    publish_results(roots["trf"])
    result = runner.run(args(roots, "--samples", "1"), client_factory=lambda **_: SamplingClient())
    assert not result["has_errors"]


@pytest.mark.parametrize("baseline_ready", [True,False])
def test_all_failed_uses_baseline_or_technical_failure(sampling_fixture, baseline_ready):
    _, roots = sampling_fixture
    if not baseline_ready:
        mark_source_pending(roots["trf"], {1})
    result = runner.run(args(roots, "--samples", "1"), client_factory=lambda **_: SamplingClient({
        1: QwenRequestError("failed", attempts=1, retriable=True)}))
    group = output(result)
    assert result["has_errors"]
    assert read_jsonl(group / "predictions.jsonl")[0]["prediction"] == (POSITIVE if baseline_ready else None)
    assert read_jsonl(group / "statuses.jsonl")[0]["status"] == ("complete" if baseline_ready else "technical_error")


def test_preview_and_missing_credentials(sampling_fixture, monkeypatch):
    _, roots = sampling_fixture
    def missing(*_args, **_kwargs):
        raise ValueError("missing credentials")
    monkeypatch.setattr(sampling_runner, "require_credentials", missing)
    result = runner.run(args(roots, "--samples", "2"), preview=True)
    assert read_jsonl(output(result) / "predictions.jsonl")[0]["prediction"] is None
    with pytest.raises(ValueError, match="credentials"):
        runner.run(args(roots, "--samples", "2"))
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_args, **_kwargs: ("fake-secret", "https://invalid.local"))
    assert not runner.run(resume_args(), client_factory=lambda **_: SamplingClient())["has_errors"]


@pytest.mark.parametrize("extra", [("--samples","4"), ("--temperature","0"), ("--limit","2"),
                                   ("--model","changed"), ("--max-tokens","1"), ("--trf-run","changed"),
                                   ("--iou-threshold", "0.6")])
def test_resume_rejects_changed_settings(sampling_fixture, extra):
    _, roots = sampling_fixture
    runner.run(args(roots, "--samples", "1"), client_factory=lambda **_: SamplingClient())
    with pytest.raises(ValueError, match="conflicts"):
        runner.run(resume_args(*extra))


@pytest.mark.parametrize("damage", ["duplicate","missing","prediction","truncated"])
def test_checkpoint_integrity_before_model_calls(sampling_fixture, monkeypatch, damage):
    _, roots = sampling_fixture
    result = runner.run(args(roots, "--samples", "1"), client_factory=lambda **_: SamplingClient())
    path = output(result) / "checkpoints.jsonl"
    rows = read_jsonl(path)
    if damage == "duplicate":
        rows.append(rows[0])
    elif damage == "missing":
        rows = []
    elif damage == "prediction":
        rows[0]["prediction"]["spans"][0]["text"] = "changed"
    atomic_write_jsonl(path, rows)
    if damage == "truncated":
        path.write_text('{"idx":',encoding="utf-8")
    monkeypatch.setattr(sampling_runner,"require_credentials",lambda *_args, **_kwargs: pytest.fail("Before model calls"))
    with pytest.raises(ValueError):
        runner.run(resume_args())


@pytest.mark.parametrize("has_errors", [False,True])
def test_cli_preserves_failure_exit_status(monkeypatch, has_errors):
    monkeypatch.setattr(runner,"run",lambda *a, **kw: {"has_errors":has_errors})
    assert runner.main(["--run-id","cli","--variant","multi_sample","--trf-run","source"]) == int(has_errors)



@pytest.mark.parametrize("extra", [("--samples", "0"), ("--samples", "-1"), ("--samples", "1.5"),
                                   ("--workers", "0"), ("--workers", "-1"), ("--workers", "1.5"),
                                   ("--scope", "both"), ("--reflection-rounds", "1"),
                                   ("--variant", "self_reflection", "--samples", "2"),
                                   ("--variant", "self_reflection", "--iou-threshold", "0.5")])
def test_invalid_cli_combinations(sampling_fixture, extra):
    _, roots = sampling_fixture
    with pytest.raises(SystemExit):
        args(roots, *extra)


@pytest.mark.parametrize("temperature", ["-1", "nan", "inf"])
def test_invalid_temperature_creates_no_run(sampling_fixture, temperature):
    workspace, roots = sampling_fixture
    with pytest.raises(ValueError):
        runner.run(args(roots, "--temperature", temperature), preview=True)
    assert not (workspace / "output/trf_interaction/.previews/sampling").exists()


def test_powershell_forwards_sample_count_and_zero_temperature(sampling_fixture, tmp_path):
    _, roots = sampling_fixture
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        pytest.skip("PowerShell is unavailable")
    output = tmp_path / "captured.json"
    capture = tmp_path / "capture.ps1"
    capture.write_text("$args | ConvertTo-Json -Compress | Set-Content -LiteralPath '"
                       + str(output).replace("'", "''") + "'\n$global:LASTEXITCODE = 0\n", encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts/trf_interaction/run.ps1"
    result = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-File", str(script),
                             "-RunId", "capture", "-Variant", "multi_sample", "-TrfRun", str(roots["trf"]),
                             "-Samples", "4", "-Temperature", "0", "-IouThreshold", "0.6",
                             "-Workers", "4", "-PythonExecutable", str(capture)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    cli = json.loads(output.read_text(encoding="utf-8-sig"))
    parsed = runner.parse_args(cli[1:])
    assert parsed.variant == "multi_sample" and parsed.samples == 4 and parsed.temperature == 0
    assert parsed.iou_threshold == 0.6 and parsed.workers == 4


@pytest.mark.parametrize("threshold", ["0", "-0.1", "1.1", "nan", "inf"])
def test_invalid_iou_threshold_creates_no_run(sampling_fixture, threshold):
    workspace, roots = sampling_fixture
    with pytest.raises(ValueError, match="iou_threshold"):
        runner.run(args(roots, "--iou-threshold", threshold), preview=True)
    assert not (workspace / "output/trf_interaction/.previews/sampling").exists()


def test_custom_iou_threshold_is_frozen_for_resume_and_reaggregation(sampling_fixture, monkeypatch):
    _, roots = sampling_fixture
    result = runner.run(args(roots, "--samples", "1", "--iou-threshold", "0.65"),
                        client_factory=lambda **_: SamplingClient())
    root = Path(result["run_root"])
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Offline"))
    assert not runner.run(resume_args("--iou-threshold", "0.65"))["has_errors"]
    reaggregated = runner.run(runner.parse_args(["--run-id", "revoted", "--reaggregate-from", str(root)]))
    for saved_root in (root, Path(reaggregated["run_root"])):
        settings = load_json(saved_root / "manifest.json")["settings"]
        assert settings["iou_threshold"] == settings["voting"]["aggregation"]["hard_match"]["iou_threshold"] == 0.65
