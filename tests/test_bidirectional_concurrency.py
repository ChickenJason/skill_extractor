"""Exercise the real bidirectional runner with controlled, offline request ordering."""

from collections import Counter
import re
import signal
from threading import Barrier, Event, Lock, get_ident

import pytest

from tests.run_fixtures import comparable_bytes

from tests.test_bidirectional_interaction import (
    ANSWERS, BRANCHES, args, change_rows, make_sources, root_of, runner, setup,
)
from bidirectional_interaction import checkpoints as storage, executor
from common.io_utils import atomic_write_json, load_json, read_jsonl
from common.qwen_client import QwenRequestError


def clients_for(respond, instances):
    class Client:
        def __init__(self, *, api_key, settings):
            self.owner = get_ident()
            self.branch = settings.chat_model.removesuffix("-model")
            self.closed = False
            instances.append(self)

        def chat(self, messages, **kwargs):
            assert self.owner == get_ident() and not self.closed
            first = messages[0]["content"]
            assert first.startswith(f"PRIVATE {self.branch} ")
            i = BRANCHES.index(self.branch)
            assert kwargs == {"temperature": i * .5, "max_tokens": 1024 + i}
            idx = int(re.search(r"idx=(\d+)", first)[1])
            number = int(re.search(r"Current interaction round: (\d+)", messages[6]["content"])[1])
            return respond((idx, number, self.branch), messages)

        def close(self):
            assert not self.closed
            self.closed = True

    return Client


def reply(key):
    idx, number, branch = key
    i = BRANCHES.index(branch)
    return {"content": ANSWERS[(idx + number + i) % len(ANSWERS)],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            "latency_ms": 10 + i, "attempts": 1 + i}


def test_shared_limit_and_independent_rounds_match_serial(setup, monkeypatch):
    roots, *_ = setup
    make_sources(roots["trf"].parent, count=3)
    caller = get_ident()
    first_three = Barrier(3, timeout=10)
    advanced = Event()
    lock = Lock()
    frozen, messages_by_key = {}, {}
    clients, events = [], []
    active = peak = 0
    write, append = storage.atomic_write_jsonl, storage.append_jsonl
    committed = set()

    def observe(path, rows):
        assert get_ident() == caller
        rows = list(rows)
        write(path, rows)
        if not frozen:
            for row in rows:
                step = row["rounds"][-1]
                assert step["round"] == 1 and all(step[b]["status"] == "pending" for b in BRANCHES)
                frozen[row["idx"], 1] = {b: step[b]["workspace"] for b in BRANCHES}

    def observe_update(path, update):
        assert get_ident() == caller
        append(path, update)
        idx, number = update["idx"], update["round"]
        if "workspaces" in update:
            assert all((idx, number - 1, b) in committed for b in BRANCHES)
            frozen[idx, number] = update["workspaces"]
        else:
            assert update["result"]["status"] == "complete"
            committed.add((idx, number, update["branch"]))

    def respond(key, messages):
        nonlocal active, peak
        idx, number, branch = key
        assert messages[6]["content"] == frozen[idx, number][branch]
        with lock:
            assert key not in messages_by_key
            messages_by_key[key] = messages
            active += 1
            peak = max(peak, active)
        try:
            if key in ((1, 1, "trf"), (1, 1, "helpfulness"), (2, 1, "trf")):
                first_three.wait()
            if key == (1, 1, "trf"):
                assert advanced.wait(10)
            if (idx, number) == (2, 2):
                assert (1, 2) not in frozen or advanced.is_set()
                advanced.set()
            return reply(key)
        finally:
            with lock:
                active -= 1

    def report(message):
        assert get_ident() == caller
        events.append(message)

    with monkeypatch.context() as patch:
        patch.setattr(storage, "atomic_write_jsonl", observe)
        patch.setattr(storage, "append_jsonl", observe_update)
        result = runner.run(args(roots, "--workers", "3", "--interaction-rounds", "2"),
                            client_factory=clients_for(respond, clients), progress=report)
    assert result["statuses"] == {"complete": 3}
    assert peak == 3 and len(messages_by_key) == 12 and len(frozen) == 6
    assert all(c.owner != caller and c.closed for c in clients)
    assert len({(c.owner, c.branch) for c in clients}) == len(clients) <= 6
    assert "tasks=3/3 requests=12 active=0" in events[-1]
    root = root_of(result)
    manifest = load_json(root / "manifest.json")
    assert "workers" not in manifest["settings"]
    stats = manifest["performance"]
    assert (stats["workers"], stats["completed_tasks"], stats["requests"]) == (3, 3, 12)
    assert stats["failed_requests"] == stats["failed_tasks"] == 0
    assert stats["total_tokens"] == 144 and stats["retry_count"] == 6
    assert stats["branch_latency_ms"] == {"trf": 10, "helpfulness": 11}
    assert stats["checkpoint_writes"] == 15 and stats["checkpoint_seconds"] > 0
    assert stats["requests_per_minute"] > 0

    def serial(key, messages):
        assert get_ident() == caller and messages_by_key.pop(key) == messages
        return reply(key)

    monkeypatch.setattr(executor, "ThreadPoolExecutor", lambda **kw: pytest.fail("unexpected pool"))
    single = runner.run(args(roots, "--run-id", "serial", "--interaction-rounds", "2"),
                        client_factory=clients_for(serial, []))
    assert not single["has_errors"] and not messages_by_key
    baseline = root_of(single)
    assert load_json(baseline / "manifest.json")["usage_summary"] == manifest["usage_summary"]
    for name in ("checkpoints.jsonl", "statuses.jsonl", "rounds.jsonl", "usage.jsonl",
                 "trf/predictions.jsonl", "helpfulness/predictions.jsonl"):
        assert comparable_bytes(root / name) == comparable_bytes(baseline / name)
    monkeypatch.setattr(runner, "require_credentials", lambda *_: pytest.fail("unexpected credentials"))
    runner.run(args(None, "--resume", "--workers", "4"))
    assert load_json(root / "manifest.json")["performance"] == stats


@pytest.mark.parametrize("before,after", [(1, 3), (3, 1), (3, 4)])
def test_failures_let_peer_finish_and_only_missing_branches_resume(setup, before, after):
    roots, *_ = setup
    make_sources(roots["trf"].parent, count=3)
    failed = {(1, 1, "trf"), (2, 2, "trf"), (2, 2, "helpfulness")}
    committed = Event()
    calls, retries = {}, []

    def fail(key, messages):
        assert key not in calls
        calls[key] = messages
        if key == (1, 1, "trf"):
            raise QwenRequestError("fake-secret", attempts=3, retriable=True)
        if key == (1, 1, "helpfulness"):
            assert committed.wait(10)
        if key in failed:
            return {**reply(key), "content": "not JSON"}
        return reply(key)

    def progress(message):
        if "idx=1 round=1 trf status=request_error" in message:
            committed.set()

    first = runner.run(args(roots, "--workers", str(before), "--interaction-rounds", "2"),
                       client_factory=clients_for(fail, []), progress=progress)
    assert first["statuses"] == {"request_error": 1, "format_error": 1, "complete": 1}
    root = root_of(first)
    assert len(calls) == 10 and "fake-secret" not in (root / "checkpoints.jsonl").read_text("utf-8")
    assert read_jsonl(root / "statuses.jsonl")[0]["branches"]["helpfulness"]["status"] == "complete"
    for branch in BRANCHES:
        predictions = read_jsonl(root / branch / "predictions.jsonl")
        assert [row["prediction"] for row in predictions[:2]] == [None, None]
    manifest = load_json(root / "manifest.json")
    stats = manifest.pop("performance")
    assert (stats["failed_requests"], stats["failed_tasks"], stats["retry_count"]) == (3, 2, 7)
    assert manifest["usage_summary"]["overall"]["calls"] == 10
    # Simulate a run interrupted before performance statistics were written.
    atomic_write_json(root / "manifest.json", manifest)

    def retry(key, messages):
        retries.append(key)
        if key in failed:
            assert calls[key] == messages
        return reply(key)

    resumed = runner.run(args(None, "--resume", "--workers", str(after)),
                         client_factory=clients_for(retry, []))
    assert resumed["status"] == "completed"
    assert Counter(retries) == Counter(failed | {(1, 2, b) for b in BRANCHES})
    manifest = load_json(root / "manifest.json")
    stats = manifest["performance"]
    assert (stats["workers"], stats["requests"], stats["completed_tasks"]) == (after, 5, 2)
    assert stats["failed_requests"] == stats["failed_tasks"] == 0
    assert manifest["usage_summary"]["overall"]["calls"] == len(read_jsonl(root / "usage.jsonl")) == 15
    assert manifest["usage_summary"]["overall"]["total_tokens"] == 14 * 12


@pytest.mark.parametrize("stop", ["progress", "sigint", "write_error", "interrupted_write"])
def test_shutdown_drains_only_after_safe_commits(setup, monkeypatch, stop):
    roots, *_ = setup
    make_sources(roots["trf"].parent, count=2)
    started = Barrier(2, timeout=10)
    stopping = Event()
    clients, requests = [], []
    save = storage.save_update
    triggered = False

    class Pool(executor.ThreadPoolExecutor):
        def shutdown(self, **kwargs):
            assert kwargs == {"wait": True, "cancel_futures": True}
            stopping.set()
            super().shutdown(**kwargs)

    def respond(key, messages):
        requests.append(key)
        started.wait()
        if key[2] == "trf":
            assert stopping.wait(10)
        return reply(key)

    def interrupt_write(root, state, branch, result):
        nonlocal triggered
        if not triggered and branch == "helpfulness":
            triggered = True
            if stop == "sigint":
                # Invoke the CLI signal handler without interrupting the test process group.
                signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            if stop == "write_error":
                raise OSError("disk unavailable")
            if stop == "interrupted_write":
                raise KeyboardInterrupt()
        save(root, state, branch, result)

    def report(message):
        if stop == "progress" and "requests=1 " in message:
            raise KeyboardInterrupt()

    with monkeypatch.context() as patch:
        patch.setattr(executor, "ThreadPoolExecutor", Pool)
        patch.setattr(storage, "save_update", interrupt_write)
        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
        try:
            with pytest.raises(OSError if stop == "write_error" else KeyboardInterrupt):
                runner.run(args(roots, "--workers", "2", "--interaction-rounds", "2"),
                           client_factory=clients_for(respond, clients), progress=report)
            assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
        finally:
            signal.signal(signal.SIGINT, previous)

    assert triggered and stopping.is_set() and all(c.closed for c in clients)
    assert Counter(requests) == Counter((1, 1, b) for b in BRANCHES)
    root = runner.PROJECT_ROOT / "output/bidirectional_interaction/experiment"
    checkpoints = read_jsonl(root / "checkpoints.jsonl")
    assert [len(c["rounds"]) for c in checkpoints] == [1, 1]
    drained = stop in ("progress", "sigint")
    assert all(checkpoints[0]["rounds"][0][b]["status"] == ("complete" if drained else "pending")
               for b in BRANCHES)
    manifest = load_json(root / "manifest.json")
    count = 2 if drained else 0
    assert manifest["usage_summary"]["overall"]["calls"] == manifest["performance"]["requests"] == count
    assert len(read_jsonl(root / "usage.jsonl")) == count
    resumed = runner.run(args(None, "--resume", "--workers", "3"),
                         client_factory=clients_for(lambda key, _: reply(key), []))
    assert resumed["status"] == "completed"
    manifest = load_json(root / "manifest.json")
    assert manifest["usage_summary"]["overall"]["calls"] == 8
    assert manifest["performance"]["requests"] == 8 - count


def test_serial_partial_pair_resumes_in_parallel(setup):
    roots, _, factory, _ = setup

    def stop(message):
        if "trf status=complete" in message:
            raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        runner.run(args(roots, "--interaction-rounds", "2"), client_factory=factory, progress=stop)
    calls = []

    def respond(key, messages):
        calls.append(key)
        return reply(key)

    result = runner.run(args(None, "--resume", "--workers", "2"),
                        client_factory=clients_for(respond, []))
    assert result["status"] == "completed"
    assert calls[0] == (1, 1, "helpfulness")
    assert sorted(calls[1:]) == sorted((1, 2, b) for b in BRANCHES)
    assert len(read_jsonl(root_of(result) / "usage.jsonl")) == 4


def test_ctrl_c_while_freezing_next_round_finishes_save_without_dispatch(setup, monkeypatch):
    roots, clients, factory, _ = setup
    save = storage.save_update

    def interrupt(root, state, branch, result):
        if branch is None and len(state.rounds) == 2:
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        save(root, state, branch, result)

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(storage, "save_update", interrupt)
            with pytest.raises(KeyboardInterrupt):
                runner.run(args(roots, "--workers", "2", "--interaction-rounds", "2"),
                           client_factory=factory)
    finally:
        signal.signal(signal.SIGINT, previous)
    root = runner.PROJECT_ROOT / "output/bidirectional_interaction/experiment"
    steps = read_jsonl(root / "checkpoints.jsonl")[0]["rounds"]
    assert len(steps) == 2 and all(steps[1][b]["status"] == "pending" for b in BRANCHES)
    assert all(len(c.messages) == 1 for c in clients.values())
    assert runner.run(args(None, "--resume"), client_factory=factory)["status"] == "completed"
    assert all(clients[b].messages[1][6]["content"] == steps[1][b]["workspace"] for b in BRANCHES)


def test_no_requests_need_no_pool_or_credentials(setup, monkeypatch):
    roots, *_ = setup

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected online setup")

    monkeypatch.setattr(executor, "ThreadPoolExecutor", unexpected)
    monkeypatch.setattr(runner, "require_credentials", unexpected)
    preview = runner.run(args(roots, "--workers", "4"), preview=True)
    assert preview["planned_logical_calls"] == 2
    change_rows(roots["trf"] / "statuses.jsonl", lambda rows: rows[0].update(status="pending"))
    skipped = runner.run(args(roots, "--workers", "4"))
    assert skipped["planned_logical_calls"] == 0
    for result in (preview, skipped):
        assert "performance" not in load_json(root_of(result) / "manifest.json")
