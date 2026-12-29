"""Concurrent standalone reflection through both real runners, using offline providers."""

from pathlib import Path
import signal
from threading import Barrier, Event, get_ident

import pytest

from tests.run_fixtures import comparable_bytes

from tests.test_trf_interaction import fixture, raw, rendered_reflection_stage
from tests.test_trf_reflection import ReflectionClient as TrfClient
from tests.test_helpfulness_reflection import ReflectionClient as HelpfulnessClient
from common import checkpoint_log, reflection_executor
from common.io_utils import atomic_write_json, load_json, read_jsonl
from common.qwen_client import QwenRequestError
from trf_interaction import reflection_runner as trf_steps, runner as trf
from helpfulness_interaction import reflection_runner as help_steps, runner as helpfulness


@pytest.fixture(params=["trf", "helpfulness"])
def branch(request, fixture, monkeypatch):
    project, roots = fixture
    if request.param == "trf":
        runner, steps, client = trf, trf_steps, TrfClient
    else:
        runner, steps, client = helpfulness, help_steps, HelpfulnessClient
        monkeypatch.setattr(runner, "PROJECT_ROOT", project)
        monkeypatch.setattr(steps, "require_credentials", lambda _: ("fake-secret", "https://invalid.local"))

    def options(*extra):
        args = ["--run-id", "reflection"]
        if "--resume" not in extra:
            args += ["--variant", "self_reflection", f"--{request.param}-run", str(roots[request.param]),
                     "--limit", "3", "--reflection-rounds", "2"]
        return runner.parse_args([*args, *extra])

    return runner, steps, client, options


@pytest.mark.parametrize("workspace", [(), ("--reflection-workspace", "revision_focus")])
def test_out_of_order_stages_match_serial_and_only_caller_commits(branch, monkeypatch, workspace):
    runner, steps, client, options = branch
    caller = get_ident()
    barrier = Barrier(2, timeout=10)
    second_advanced = Event()
    clients, events, saved = [], [], {}
    request, save = steps.run_reflection_step, checkpoint_log.append_jsonl

    class Client:
        def __init__(self, **kwargs):
            self.owner = get_ident()
            self.closed = False
            self.calls = 0
            clients.append(self)

        def chat(self, messages, **kwargs):
            assert get_ident() == self.owner and not self.closed
            self.calls += 1
            # The original fixture caches replies by prefix. Here two identical
            # sentences have different baseline annotations, so respond from W only.
            return client().chat(messages, **kwargs)

        def close(self):
            self.closed = True

    def save_on_caller(path, event):
        assert get_ident() == caller
        save(path, event)
        saved[event["idx"]] = (event["round"] - 1) * 2 + int(event["stage"][-1]) - 1

    def run_stage(api, prompt, *args, **kwargs):
        idx, stage = prompt["idx"], prompt["stage"]
        pos = (prompt["round"] - 1) * 2 + int(stage[-1]) - 2
        assert saved.get(idx, 0) == pos
        if idx in (1, 2) and pos == 0:
            barrier.wait()
            if idx == 1:
                assert second_advanced.wait(10)
        if idx == 2 and pos == 1:
            second_advanced.set()
        return request(api, prompt, *args, **kwargs)

    def report(message):
        assert get_ident() == caller
        events.append(message)

    with monkeypatch.context() as patch:
        patch.setattr(steps, "run_reflection_step", run_stage)
        patch.setattr(checkpoint_log, "append_jsonl", save_on_caller)
        result = runner.run(options("--workers", "2", *workspace), client_factory=Client, progress=report)
    assert result["status"] == "completed"
    assert len(clients) == len({c.owner for c in clients}) == 2
    assert all(c.owner != caller and c.closed for c in clients)
    assert sum(c.calls for c in clients) == 12
    assert any("stages=12/12" in line and "ETA=" in line for line in events)
    root = Path(result["run_root"])
    manifest = load_json(root / "manifest.json")
    assert "workers" not in manifest["settings"]
    assert manifest["usage_requests"][0]["idx"] == 2
    for idx in (1, 2, 3):
        assert [(r["round"], r["stage"]) for r in manifest["usage_requests"] if r["idx"] == idx] == [
            (n, stage) for n in (1, 2) for stage in ("stage2", "stage3")]
    stats = manifest["performance"]
    assert (stats["workers"], stats["completed_tasks"], stats["completed_stages"]) == (2, 3, 12)
    assert stats["failed_tasks"] == stats["failed_stages"] == stats["skipped_stages"] == 0
    assert stats["requests_per_minute"] > 0 and stats["tasks_per_minute"] > 0
    assert set(stats["stage_latency_ms"]) == {"stage2", "stage3"}
    assert stats["total_tokens"] == manifest["usage_all_attempts"]["total_tokens"] > 0
    monkeypatch.setattr(reflection_executor, "ThreadPoolExecutor", lambda **kw: pytest.fail("unexpected pool"))
    serial = runner.run(options("--run-id", "serial", *workspace), client_factory=Client)
    baseline = Path(serial["run_root"])
    assert load_json(baseline / "manifest.json")["usage_all_attempts"] == manifest["usage_all_attempts"]
    for name in ("checkpoints.jsonl", "statuses.jsonl", "predictions.jsonl"):
        path = Path("self_reflection_all") / name
        assert comparable_bytes(root / path) == comparable_bytes(baseline / path)
    runner.run(options("--resume", "--workers", "4"))
    assert load_json(root / "manifest.json")["performance"] == stats


def test_failures_stop_only_affected_tasks_and_retry_exact_stages(branch):
    runner, _, client, options = branch

    class Client(client):
        def chat(self, messages, **kwargs):
            prefix = messages[0]["content"]
            stage = rendered_reflection_stage(messages)
            if "Project Management ." in prefix and stage == 1:
                return raw("bad format")
            if 'Target sentence: "SQL and SQL"' in prefix and stage == 2:
                raise QwenRequestError("fake-secret", attempts=3, retriable=True)
            return super().chat(messages, **kwargs)

    result = runner.run(options("--limit", "4", "--workers", "3"), client_factory=lambda **_: Client())
    root = Path(result["run_root"])
    assert result["status"] == "completed_with_errors"
    rows = read_jsonl(root / "self_reflection_all/checkpoints.jsonl")
    assert [r["status"] for r in rows] == ["complete", "complete", "format_error", "request_error"]
    assert [len(r["responses"]) for r in rows] == [4, 4, 0, 1]
    assert rows[2]["prediction"] is rows[3]["prediction"] is None
    assert "fake-secret" not in str(rows)
    manifest = load_json(root / "manifest.json")
    stats = manifest["performance"]
    assert (stats["completed_tasks"], stats["failed_tasks"], stats["retry_count"]) == (2, 2, 2)
    assert (stats["completed_stages"], stats["failed_stages"], stats["skipped_stages"]) == (9, 2, 5)
    assert stats["total_tokens"] == manifest["usage_all_attempts"]["total_tokens"] + 5
    retry = client()
    assert runner.run(options("--resume"), client_factory=lambda **_: retry)["status"] == "completed"
    assert len(retry.messages) == 7
    assert [rendered_reflection_stage(m) for m in retry.messages] == [1, 2, 1, 2, 2, 1, 2]
    resumed = load_json(root / "manifest.json")
    assert resumed["performance"]["workers"] == 1 and resumed["performance"]["completed_stages"] == 7
    assert resumed["usage_requests"][:9] == manifest["usage_requests"]
    assert len({(r["idx"], r["round"], r["stage"]) for r in resumed["usage_requests"]}) == 16


def test_interrupt_drains_inflight_stages_without_dispatching_successors(branch, monkeypatch):
    runner, steps, client, options = branch
    started = Barrier(2, timeout=10)
    shutdown = Event()
    calls = []
    original = steps.run_reflection_step

    class Pool(reflection_executor.ThreadPoolExecutor):
        def shutdown(self, **kwargs):
            shutdown.set()
            super().shutdown(**kwargs)

    def run_stage(api, prompt, *args, **kwargs):
        calls.append((prompt["idx"], prompt["stage"]))
        started.wait()
        if prompt["idx"] == 2:
            assert shutdown.wait(10)
        return original(api, prompt, *args, **kwargs)

    def stop(message):
        if "stages=1/12" in message:
            raise KeyboardInterrupt()

    with monkeypatch.context() as patch:
        patch.setattr(reflection_executor, "ThreadPoolExecutor", Pool)
        patch.setattr(steps, "run_reflection_step", run_stage)
        with pytest.raises(KeyboardInterrupt):
            runner.run(options("--workers", "2"), client_factory=lambda **_: client(), progress=stop)
    assert sorted(calls) == [(1, "stage2"), (2, "stage2")]
    root = runner.PROJECT_ROOT / "output" / runner.__package__ / "reflection"
    rows = read_jsonl(root / "self_reflection_all/checkpoints.jsonl")
    assert [len(r["responses"]) for r in rows] == [1, 1, 0]
    manifest = load_json(root / "manifest.json")
    assert len(manifest["usage_requests"]) == manifest["performance"]["completed_stages"] == 2
    assert manifest["performance"]["completed_tasks"] == 0
    # A previous version's stage checkpoints remain sufficient for a concurrent resume.
    del manifest["performance"]
    atomic_write_json(root / "manifest.json", manifest)
    result = runner.run(options("--resume", "--workers", "3"), client_factory=lambda **_: client())
    resumed = load_json(root / "manifest.json")
    assert result["status"] == "completed"
    assert resumed["performance"]["completed_stages"] == 10
    assert len(resumed["usage_requests"]) == 12


def test_preview_zero_rounds_and_invalid_workers(branch, monkeypatch):
    runner, _, _, options = branch
    monkeypatch.setattr(reflection_executor, "ThreadPoolExecutor", lambda **kw: pytest.fail("unexpected pool"))
    for value in ("0", "-2", "1.5"):
        with pytest.raises(SystemExit):
            options("--workers", value)
    preview = runner.run(options("--workers", "2"), preview=True)
    zero = runner.run(options("--workers", "2", "--reflection-rounds", "0"))
    for root in (preview["preview_root"], zero["run_root"]):
        assert "performance" not in load_json(Path(root) / "manifest.json")


def test_ctrl_c_during_checkpoint_keeps_usage_in_sync(branch, monkeypatch):
    runner, steps, client, options = branch
    barrier = Barrier(2, timeout=10)
    request, save = steps.run_reflection_step, checkpoint_log.append_jsonl
    interrupted = False

    def simultaneous(api, prompt, *args, **kwargs):
        barrier.wait()
        return request(api, prompt, *args, **kwargs)

    def interrupt_before_write(path, event):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            # Invoke Python's handler directly, without signalling other processes.
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        save(path, event)

    monkeypatch.setattr(steps, "run_reflection_step", simultaneous)
    monkeypatch.setattr(checkpoint_log, "append_jsonl", interrupt_before_write)
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            runner.run(options("--workers", "2"), client_factory=lambda **_: client())
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    finally:
        signal.signal(signal.SIGINT, previous)
    root = runner.PROJECT_ROOT / "output" / runner.__package__ / "reflection"
    rows = read_jsonl(root / "self_reflection_all/checkpoints.jsonl")
    assert [len(r["responses"]) for r in rows] == [1, 1, 0]
    manifest = load_json(root / "manifest.json")
    assert sorted(r["idx"] for r in manifest["usage_requests"]) == [1, 2]
    assert manifest["performance"]["completed_stages"] == 2
