"""Offline Fusion tests with distinct sentences and controlled completion order."""

from collections import Counter
import json
from pathlib import Path
import shutil
import signal
import subprocess
from threading import Barrier, Event, Lock, get_ident

import pytest

from common import checkpoint_log, run_contract
from common.io_utils import atomic_write_json, atomic_write_jsonl, load_json, read_jsonl
from common.qwen_client import QwenRequestError
from common.skill_spans import PARSER_VERSION
from fusion_agent import checkpoints, executor, runner
from tests.run_fixtures import comparable_bytes, header, publish_results


def sources(project, count=6, skip=()):
    atomic_write_json(project / "sources.json", {"trf": "trf", "helpfulness": "helpfulness"})
    for branch in ("trf", "helpfulness"):
        path = project / branch
        atomic_write_json(path / "manifest.json", {
            **header(branch=branch),
            "compatibility": {
                "parser_version": PARSER_VERSION,
                "model": {"name": branch, "enable_thinking": False, "structured_output": True},
                "generation": {"temperature": .5, "max_tokens": 100, "timeout_seconds": 5,
                               "max_retries": 3},
            },
        })
        indices = range(count, 0, -1)
        empty = {"has_skill": False, "spans": []}
        atomic_write_jsonl(path / "predictions.jsonl", [
            {"idx": i, "sentence": f"Use SQL in task {i}", "prediction": None if i in skip else empty}
            for i in indices])
        atomic_write_jsonl(path / "statuses.jsonl", [
            {"idx": i, "status": "format_error" if i in skip else "complete"} for i in indices])
        publish_results(path)


@pytest.fixture
def root(tmp_path, monkeypatch):
    sources(tmp_path)
    monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(runner, "require_credentials", lambda _: ("secret", "https://invalid.local"))
    return tmp_path / "output/fusion_agent/one"


def reply(idx):
    return {"content": json.dumps({"annotated_sentence": f"Use <skill>SQL</skill> in task {idx}"}),
            "usage": {"prompt_tokens": 10, "completion_tokens": idx, "total_tokens": 10 + idx,
                      "cached_tokens": 4},
            "latency_ms": 42, "attempts": 2}


def run(*options, respond=reply, run_id="one", progress=None, clients=None):
    class Client:
        def __init__(self, *, api_key, settings):
            assert settings.chat_model == "trf" and api_key == "secret"
            self.owner = get_ident()
            self.closed = False
            if clients is not None:
                clients.append(self)

        def chat(self, messages, **kwargs):
            assert self.owner == get_ident() and not self.closed
            assert kwargs == {"temperature": 0.0, "max_tokens": 100}
            sentence = json.loads(messages[1]["content"].splitlines()[-1])["sentence"]
            return respond(int(sentence.split()[-1]))

        def close(self):
            assert not self.closed
            self.closed = True

    cli = ["--run-id", run_id, *options]
    if "--resume" not in cli:
        cli.extend(["--sources-config", "sources.json"])
    return runner.run(runner.parse_args(cli), client_factory=Client, progress=progress)


def test_dynamic_dispatch_single_writer_and_serial_equivalence(root, monkeypatch):
    caller = get_ident()
    start = Barrier(3, timeout=10)
    fourth_saved = Event()
    lock = Lock()
    active = peak = 0
    clients, commits, messages = [], [], []
    writes = Counter()
    append = checkpoint_log.append_jsonl

    def respond(idx):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            if idx <= 3:
                start.wait()
            if idx == 1:
                assert fourth_saved.wait(10)
            return reply(idx)
        finally:
            with lock:
                active -= 1

    def save(path, event):
        assert get_ident() == caller and path == root / checkpoint_log.UPDATES
        append(path, event)
        commits.append(event["idx"])
        if event["idx"] == 4:
            fourth_saved.set()

    def write(path, rows):
        assert get_ident() == caller
        writes[path.name] += 1
        atomic_write_jsonl(path, rows)

    def report(message):
        assert get_ident() == caller
        messages.append(message)

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint_log, "append_jsonl", save)
        patch.setattr(checkpoints, "atomic_write_jsonl", write)
        patch.setattr(runner, "atomic_write_jsonl", write)
        patch.setattr(run_contract, "atomic_write_jsonl", write)
        result = run("--workers", "3", respond=respond, progress=report, clients=clients)
    assert result["statuses"] == {"complete": 6}
    assert peak == 3 and sorted(commits) == list(range(1, 7))
    assert commits.index(4) < commits.index(1)
    assert len(clients) == len({c.owner for c in clients}) == 3
    assert all(c.owner != caller and c.closed for c in clients)
    assert "6/6" in messages[-1] and "active=0" in messages[-1]
    assert writes == {"prompts.jsonl": 1, "checkpoints.jsonl": 2, "predictions.jsonl": 2,
                      "statuses.jsonl": 2, "usage.jsonl": 2}
    assert not (root / checkpoint_log.UPDATES).exists()

    manifest = load_json(root / "manifest.json")
    assert "workers" not in manifest["settings"]
    stats = manifest["performance"]
    assert stats["workers"] == 3 and stats["failed_tasks"] == 0
    assert stats["completed_tasks"] == stats["checkpoint_writes"] == stats["retry_count"] == 6
    assert stats["total_tokens"] == 81 and stats["stage_latency_ms"] == {"fusion": 42}
    assert stats["tasks_per_minute"] > 0 and stats["checkpoint_seconds"] >= 0

    monkeypatch.setattr(executor, "ThreadPoolExecutor", lambda **_: pytest.fail("unexpected pool"))
    serial = Path(run(run_id="serial")["run_root"])
    for name in [*writes, "input_snapshot.json"]:
        assert comparable_bytes(serial / name) == comparable_bytes(root / name)
    assert load_json(serial / "manifest.json")["usage_summary"] == manifest["usage_summary"]
    monkeypatch.setattr(runner, "require_credentials", lambda _: pytest.fail("credentials"))
    (root / "predictions.jsonl").unlink()
    run("--resume", "--workers", "4")
    assert (root / "predictions.jsonl").read_bytes() == (serial / "predictions.jsonl").read_bytes()
    assert load_json(root / "manifest.json")["performance"] == stats


@pytest.mark.parametrize("before,after", [(1, 4), (4, 1), (4, 2)])
def test_retry_only_failures_and_rebuild_usage(root, monkeypatch, before, after):
    sources(runner.PROJECT_ROOT, skip=(4,))
    monkeypatch.setattr(runner, "REFRESH_SECONDS", 0)
    retried = []
    snapshots = []

    def fail(idx):
        if idx == 2:
            raise QwenRequestError("secret", attempts=3, retriable=True)
        if idx == 5:
            return {**reply(idx), "content": "bad JSON"}
        return reply(idx)

    def report(message):
        if "status=" in message:
            snapshots.append(load_json(root / "manifest.json"))

    def retry(idx):
        retried.append(idx)
        return reply(idx)

    first = run("--workers", str(before), respond=fail, progress=report)
    assert first["statuses"] == {"complete": 3, "format_error": 1, "request_error": 1,
                                 "skipped_source_invalid": 1}
    assert first["planned_logical_calls"] == 5
    assert [m["usage_summary"]["calls"] for m in snapshots] == [1, 2, 3, 4, 5]
    assert snapshots[-1]["statuses"] == first["statuses"]
    assert snapshots[-1]["performance"]["retry_count"] == 6
    assert "secret" not in (root / "checkpoints.jsonl").read_text(encoding="utf-8")
    last = run("--resume", "--workers", str(after), respond=retry)
    assert sorted(retried) == [2, 5]
    assert last["status"] == "completed_with_errors"
    assert last["statuses"] == {"complete": 5, "skipped_source_invalid": 1}
    manifest = load_json(root / "manifest.json")
    stats = manifest["performance"]
    assert stats["workers"] == after and stats["completed_tasks"] == 2
    assert stats["total_tokens"] == 27 and stats["failed_tasks"] == 0
    assert manifest["usage_summary"]["calls"] == 7
    assert manifest["usage_summary"]["total_tokens"] == 82
    assert [(r["idx"], r["attempt"]) for r in read_jsonl(root / "usage.jsonl")] == [
        (1, 1), (2, 1), (2, 2), (3, 1), (5, 1), (5, 2), (6, 1)]


def test_measurement_never_changes_format_handling(root):
    def respond(idx):
        usage = {1: {"total_tokens": "12"}, 2: {"total_tokens": "bad"}, 3: ["bad"]}[idx]
        return {**reply(idx), "usage": usage, "attempts": "unknown", "latency_ms": "bad"}

    result = run("--workers", "2", "--limit", "3", respond=respond)
    assert result["statuses"] == {"complete": 1, "format_error": 2}
    manifest = load_json(root / "manifest.json")
    assert manifest["usage_summary"]["total_tokens"] == manifest["performance"]["total_tokens"] == 12
    assert run("--resume")["status"] == "completed"


@pytest.mark.parametrize("stop", ["ctrl_c", "write_error", "torn_write"])
def test_shutdown_stops_dispatch_and_drains_only_after_safe_commits(root, monkeypatch, stop):
    started = Barrier(2, timeout=10)
    shutdown = Event()
    calls, clients, retries = [], [], []
    append = checkpoint_log.append_jsonl

    class Pool(executor.ThreadPoolExecutor):
        def shutdown(self, **kwargs):
            assert kwargs == {"wait": True, "cancel_futures": True}
            shutdown.set()
            super().shutdown(**kwargs)

    def respond(idx):
        calls.append(idx)
        started.wait()
        if idx == 2:
            assert shutdown.wait(10)
        return reply(idx)

    def interrupt(path, update):
        if update["idx"] == 1:
            if stop == "write_error":
                raise OSError("disk unavailable")
            if stop == "torn_write":
                with path.open("ab") as stream:
                    stream.write(b'{"idx":1,"result":"\xe4\xb8')
                raise KeyboardInterrupt()
            # Exercise the CLI signal handler without signalling the test process group.
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        append(path, update)

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(executor, "ThreadPoolExecutor", Pool)
            patch.setattr(checkpoint_log, "append_jsonl", interrupt)
            with pytest.raises(OSError if stop == "write_error" else KeyboardInterrupt):
                run("--workers", "2", respond=respond, clients=clients)
            assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    finally:
        signal.signal(signal.SIGINT, previous)
    assert sorted(calls) == [1, 2] and all(c.closed for c in clients)
    saved = 2 if stop == "ctrl_c" else 0
    manifest = load_json(root / "manifest.json")
    assert "completed_at" not in manifest
    assert manifest["performance"]["checkpoint_writes"] == manifest["usage_summary"]["calls"] == saved
    assert len(read_jsonl(root / "usage.jsonl")) == saved
    if stop == "torn_write":
        assert not (root / checkpoint_log.UPDATES).read_bytes().endswith(b"\n")
    result = run("--resume", "--workers", "3", respond=lambda i: retries.append(i) or reply(i))
    assert result["status"] == "completed" and sorted(retries) == list(range(saved + 1, 7))
    assert len(read_jsonl(root / "usage.jsonl")) == 6
    assert not (root / checkpoint_log.UPDATES).exists()


@pytest.mark.parametrize("replaced", [False, True])
def test_replay_before_and_after_snapshot_replacement(root, monkeypatch, replaced):
    def crash(path, rows):
        if replaced:
            atomic_write_jsonl(path, rows)
        raise OSError("crash before log cleanup")

    def respond(idx):
        if idx == 2:
            return {**reply(idx), "content": "bad reply"}
        return reply(idx)

    with monkeypatch.context() as patch:
        patch.setattr(checkpoints, "atomic_write_jsonl", crash)
        with pytest.raises(OSError, match="cleanup"):
            run("--limit", "3", "--workers", "3", respond=respond)
    log = root / checkpoint_log.UPDATES
    assert len(read_jsonl(log)) == 3
    with log.open("ab") as stream:
        stream.write(b'{"result":"\xe4\xb8')
    retried = []
    run("--resume", respond=lambda i: retried.append(i) or reply(i))
    assert retried == [2] and not log.exists()
    assert [(r["idx"], r["attempt"], r["status"]) for r in read_jsonl(root / "usage.jsonl")] == [
        (1, 1, "complete"), (2, 1, "format_error"), (2, 2, "complete"), (3, 1, "complete")]
    manifest = load_json(root / "manifest.json")
    assert manifest["performance"]["completed_tasks"] == 1
    assert manifest["usage_summary"]["calls"] == 4
    assert manifest["usage_summary"]["total_tokens"] == 48


def test_last_durable_append_repairs_without_credentials_or_pool(root, monkeypatch):
    append = checkpoint_log.append_jsonl

    def crash(path, event):
        append(path, event)
        raise OSError("after sync")

    monkeypatch.setattr(checkpoint_log, "append_jsonl", crash)
    with pytest.raises(OSError, match="after sync"):
        run("--limit", "1")
    assert read_jsonl(root / "checkpoints.jsonl")[0]["status"] == "pending"
    monkeypatch.setattr(runner, "require_credentials", lambda _: pytest.fail("credentials"))
    monkeypatch.setattr(executor, "ThreadPoolExecutor", lambda **_: pytest.fail("pool"))
    assert run("--resume", "--workers", "4")["status"] == "completed"
    assert not (root / checkpoint_log.UPDATES).exists()
    assert load_json(root / "manifest.json")["usage_summary"]["total_tokens"] == 11
    assert read_jsonl(root / "statuses.jsonl")[0]["status"] == "complete"


@pytest.mark.parametrize("damage", [
    "json", "idx", "attempt", "duplicate", "prediction", "usage", "config", "conflict", "template", "content", "audit", "fields",
])
def test_corrupt_log_or_template_stops_before_any_write_or_request(root, monkeypatch, damage):
    def crash(path, rows):
        if damage == "conflict":
            atomic_write_jsonl(path, rows)
        raise OSError("before cleanup")

    with monkeypatch.context() as patch:
        patch.setattr(checkpoints, "atomic_write_jsonl", crash)
        with pytest.raises(OSError, match="cleanup"):
            run("--limit", "2")
    path = root / checkpoint_log.UPDATES
    events = read_jsonl(path)
    event = events[-1]
    if damage == "json":
        with path.open("ab") as stream:
            stream.write(b'{"broken":\n')
    elif damage == "template":
        monkeypatch.setattr(runner, "_template_material", lambda: ["changed"])
    else:
        if damage in ("idx", "attempt"):
            event[damage] = 99
        elif damage == "duplicate":
            events.append(event)
        elif damage == "prediction":
            event["result"]["prediction"] = None
        elif damage == "usage":
            del event["result"]["usage"]["total_tokens"]
        elif damage == "content":
            event["result"]["content"] = reply(99)["content"]
        elif damage == "audit":
            event["result"]["reconstruction"] = {}
        elif damage == "fields":
            event["result"]["prompt_version"] = "obsolete"
        elif damage == "config":
            event["checkpoint_sha256"] = "b" * 64
        elif damage == "conflict":
            event["result"]["usage"]["total_tokens"] += 1
        atomic_write_jsonl(path, events)
    monkeypatch.setattr(runner, "require_credentials", lambda _: pytest.fail("credentials"))
    before = {p: p.read_bytes() for p in root.iterdir()}
    with pytest.raises(ValueError, match="checkpoint_updates|template"):
        run("--resume", "--workers", "3")
    assert before == {p: p.read_bytes() for p in root.iterdir()}
    if damage not in ("json", "template", "config", "duplicate"):
        # Exercise semantic validation independently of checksum rejection.
        event.pop("checkpoint_sha256")
        events[-1] = run_contract.bind_checkpoint(event, load_json(root / "manifest.json")["config_sha256"])
        atomic_write_jsonl(path, events)
        before = {p: p.read_bytes() for p in root.iterdir()}
        with pytest.raises(ValueError, match="checkpoint_updates"):
            run("--resume", "--workers", "3")
        assert before == {p: p.read_bytes() for p in root.iterdir()}


def test_foreign_snapshot_cannot_be_resumed(root, monkeypatch):
    run()
    other = Path(run(run_id="other")["run_root"])
    shutil.copyfile(other / "checkpoints.jsonl", root / "checkpoints.jsonl")
    before = {p: p.read_bytes() for p in root.iterdir()}
    monkeypatch.setattr(runner, "require_credentials", lambda _: pytest.fail("credentials"))
    with pytest.raises(ValueError, match="identity"):
        run("--resume")
    assert before == {p: p.read_bytes() for p in root.iterdir()}


def test_offline_paths_and_invalid_workers_never_dispatch(root, monkeypatch):
    monkeypatch.setattr(runner, "require_credentials", lambda _: pytest.fail("credentials"))
    monkeypatch.setattr(executor, "ThreadPoolExecutor", lambda **_: pytest.fail("pool"))
    for value in ("0", "-1", "2.5", "bad"):
        with pytest.raises(SystemExit):
            run("--workers", value)
    assert not root.exists()
    preview = run("--preview", "--workers", "4")
    assert preview["planned_logical_calls"] == 6
    sources(runner.PROJECT_ROOT, count=2, skip=(1, 2))
    for options in ([], ["--resume"]):
        assert run(*options, "--workers", "4")["statuses"] == {"skipped_source_invalid": 2}
    for path in (root, Path(preview["preview_root"])):
        assert "performance" not in load_json(path / "manifest.json")
        assert not (path / checkpoint_log.UPDATES).exists()


def test_powershell_forwards_workers_without_rounding(tmp_path):
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        pytest.skip("PowerShell unavailable")
    capture = tmp_path / "capture.ps1"
    capture.write_text("$args | ConvertTo-Json -Compress\n$global:LASTEXITCODE = 0\n")
    cmd = [shell, "-NoProfile", "-NonInteractive", "-File",
           str(runner.PROJECT_ROOT / "scripts/fusion_agent/run.ps1"),
           "-RunId", "one", "-Resume", "-PythonExecutable", str(capture), "-Workers"]
    result = subprocess.run([*cmd, "4"], capture_output=True, text=True, check=True)
    args = runner.parse_args(json.loads(result.stdout)[1:])
    assert args.workers == 4 and args.resume
    for invalid in ("0", "2.5"):
        result = subprocess.run([*cmd, invalid], capture_output=True)
        assert result.returncode != 0 and not result.stdout


@pytest.mark.parametrize("invalid", [None, [], {"predictions.jsonl": 1}])
def test_invalid_results_header_preserves_snapshot_and_log(root, monkeypatch, invalid):
    with monkeypatch.context() as patch:
        def crash(*args):
            raise OSError("before compact")
        patch.setattr(checkpoints, "atomic_write_jsonl", crash)
        with pytest.raises(OSError, match="before compact"):
            run("--limit", "2")
    assert (root / checkpoint_log.UPDATES).is_file()
    path = root / "manifest.json"
    atomic_write_json(path, {**load_json(path), "results_sha256": invalid})
    before = {p: p.read_bytes() for p in root.iterdir()}
    monkeypatch.setattr(runner, "require_credentials", lambda _: pytest.fail("credentials"))
    with pytest.raises(ValueError, match="results_sha256"):
        run("--resume")
    assert before == {p: p.read_bytes() for p in root.iterdir()}


@pytest.mark.parametrize("damage", ["provider", "model", "settings"])
def test_cannot_switch_provider_or_source_model(root, tmp_path, damage):
    if damage == "settings":
        path = tmp_path / "trf/manifest.json"
        manifest = load_json(path)
        manifest["compatibility"]["model"]["name"] = "different"
        args = ["--preview"]
    else:
        run("--limit", "1")
        path = root / "manifest.json"
        manifest = load_json(path)
        if damage == "provider":
            manifest["provider"]["prompt_version"] = "obsolete"
        else:
            manifest["model"] = {"provider": "openai"}
        args = ["--resume"]
    atomic_write_json(path, manifest)
    with pytest.raises(ValueError, match="provider|configuration"):
        run(*args)
    assert load_json(path) == manifest


def test_fusion_rejects_changed_bidirectional_settings(tmp_path, monkeypatch):
    from tests import test_bidirectional_interaction as bi
    roots, _, factory, _ = bi.setup.__wrapped__(tmp_path, monkeypatch)
    source = bi.root_of(bi.runner.run(bi.args(roots), client_factory=factory))
    path = source / "manifest.json"
    manifest = load_json(path)
    manifest["settings"]["branches"]["trf"]["model"]["name"] = "different"
    atomic_write_json(path, manifest)
    monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)
    atomic_write_json(tmp_path / "sources.json", {b: str(source) for b in roots})
    with pytest.raises(ValueError, match="configuration"):
        run("--preview")


def test_fusion_accepts_a_replayed_snapshot_only_if_it_catches_up(root):
    path = root / "checkpoints.jsonl"
    initial = []

    def capture(idx):
        if not initial:
            initial.append(path.read_bytes())
        return reply(idx)

    run("--limit", "2", respond=capture)
    path.write_bytes(initial[0])
    clients = []
    with pytest.raises(ValueError, match="checkpoint progress"):
        run("--resume", clients=clients)
    assert not clients and path.read_bytes() == initial[0]
