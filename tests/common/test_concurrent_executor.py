"""Deterministic tests for bounded work, main-thread writes and cancellation."""

from pathlib import Path
import sys
from threading import Barrier, Event, get_ident
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from common import concurrent_executor as executor
from common.qwen_client import QwenClient, QwenSettings


def execute(count, workers, run, commit, factory=object, progress=None):
    stats = executor.Performance(workers)
    executor.execute_conversations(
        [executor.Conversation({"idx": idx}) for idx in range(count)],
        create_client=factory, run_conversation=run, generation={}, secrets=[],
        commit=commit, progress=progress, performance=stats,
    )
    return stats.snapshot()


def test_four_independent_clients_reused_and_only_caller_publishes():
    caller = get_ident()
    barrier = Barrier(4, timeout=5)
    clients, results, updates = [], [], []

    class Client:
        def __init__(self):
            self.owner = get_ident()
            self.calls = 0
            self.closed = False
            clients.append(self)

        def chat(self):
            assert get_ident() == self.owner and not self.closed
            self.calls += 1
            barrier.wait()
            return {"latency_ms": 123, "attempts": 2, "usage": {"total_tokens": 5}}

        def close(self):
            self.closed = True

    def run(client, record, generation, *, on_stage, **kwargs):
        on_stage("stage1")
        client.chat()
        return {"status": "complete", "idx": record["idx"]}

    def commit(task, result):
        assert get_ident() == caller
        assert task.record["idx"] == result["idx"]
        results.append(result["idx"])

    def report(message):
        assert get_ident() == caller
        updates.append(message)

    stats = execute(8, 4, run, commit, Client, report)
    assert len(clients) == len({c.owner for c in clients}) == 4
    assert all(c.closed and c.calls == 2 and c.owner != caller for c in clients)
    assert sorted(results) == list(range(8))
    assert stats["completed_tasks"] == stats["retry_count"] == 8
    assert stats["failed_tasks"] == 0 and stats["total_tokens"] == 40
    assert stats["stage_latency_ms"] == {"stage1": 123}
    assert stats["tasks_per_minute"] > 0
    assert "8/8" in updates[-1] and "ETA=" in updates[-1]


def test_serial_path_never_starts_a_pool(monkeypatch):
    monkeypatch.setattr(executor, "ThreadPoolExecutor", lambda **kw: pytest.fail("pool"))
    results = []

    def run(client, record, generation, **kwargs):
        return {"status": "complete"}

    execute(3, 1, run, lambda task, result: results.append(task.record["idx"]))
    assert results == [0, 1, 2]


@pytest.mark.parametrize("interrupt", [True, False])
def test_stop_at_stage_boundary_and_only_drain_after_interrupt(monkeypatch, interrupt):
    started = Barrier(3, timeout=5)
    shutdown = Event()
    commits = []
    submitted = []
    continued = []

    class Pool(executor.ThreadPoolExecutor):
        def submit(self, fn, task):
            submitted.append(task.record["idx"])
            return super().submit(fn, task)

        def shutdown(self, **kwargs):
            shutdown.set()
            super().shutdown(**kwargs)

    monkeypatch.setattr(executor, "ThreadPoolExecutor", Pool)

    def run(client, record, generation, *, on_stage, **kwargs):
        idx = record["idx"]
        on_stage("stage1")
        started.wait()
        if idx:
            assert shutdown.wait(5)
            if idx == 1:
                on_stage("stage2")
                continued.append(idx)
        return {"status": "complete"}

    def commit(task, result):
        if task.record["idx"] == 0:
            if interrupt:
                raise KeyboardInterrupt()
            raise OSError("disk full")
        commits.append(task.record["idx"])

    with pytest.raises(KeyboardInterrupt if interrupt else OSError):
        execute(10, 3, run, commit)
    assert submitted == [0, 1, 2]
    assert not continued
    assert commits == ([2] if interrupt else [])


def test_close_releases_only_initialized_http_clients():
    sdk = Mock()
    client = QwenClient(api_key="fake", settings=QwenSettings("model", "https://invalid.local"),
                        client=sdk)
    client.close()
    client.close()
    sdk.close.assert_called_once_with()
