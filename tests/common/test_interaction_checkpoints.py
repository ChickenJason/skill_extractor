"""Incremental persistence through the TRF and Helpfulness entry points."""

from collections import Counter
from pathlib import Path

import pytest

from tests import test_trf_sampling as ts, test_helpfulness_sampling as hs
from tests import test_trf_reflection as tr, test_helpfulness_reflection as hr
from tests.test_trf_interaction import fixture, args as mixed_args, Client
from common import checkpoint_log, io_utils
from common.io_utils import load_json, read_jsonl


@pytest.fixture(params=["trf-reflect", "help-reflect", "trf-sample", "help-sample"])
def run_case(request, fixture, monkeypatch):
    project, roots = fixture
    branch, mode = request.param.split("-")
    reflect = mode == "reflect"
    if branch == "trf":
        module = tr if reflect else ts
        options = tr.reflection_args(roots, "--reflection-rounds", "2") if reflect else ts.args(
            roots, "--samples", "3")
    else:
        module = hr if reflect else hs
        source = roots["helpfulness"]
        hs.save_source(source)
        hr.add_conversations(source)
        options = hr.args(source, "--reflection-rounds", "2") if reflect else hs.args(
            source, "--samples", "3")
        monkeypatch.setattr(module.runner, "PROJECT_ROOT", project)
    for entry in (ts.sampling_runner, hs.sampling_runner, hr.reflection_runner):
        monkeypatch.setattr(entry, "require_credentials", lambda *_: ("fake", "https://invalid.local"))
    runner = module.runner
    root = project / "output" / runner.__package__ / options.run_id
    group = root / ("self_reflection_all" if reflect else "multi_sample_all")
    client = module.ReflectionClient if reflect else ts.SamplingClient if branch == "trf" else hs.FakeClient

    def run(*, resume=False, actions=None):
        api = client(actions)
        args = module.resume_args("--workers", "2") if resume else options
        result = runner.run(args, client_factory=lambda **_: api)
        return result, api.messages

    return run, group, reflect


def test_only_boundary_snapshots_and_one_append_per_result(run_case, monkeypatch):
    run, group, reflect = run_case
    writes = Counter()
    original = io_utils._atomic_write
    append = checkpoint_log.append_jsonl
    events = []

    def observe(path, text):
        writes[path.name] += 1
        original(path, text)

    def track(path, row):
        append(path, row)
        events.append(row)

    monkeypatch.setattr(io_utils, "_atomic_write", observe)
    monkeypatch.setattr(checkpoint_log, "append_jsonl", track)
    result, calls = run()
    assert result["status"] == "completed"
    assert len(calls) == (6 if reflect else 9)
    for name in ("checkpoints.jsonl", "predictions.jsonl", "statuses.jsonl"):
        assert writes[name] == 2
    assert writes["manifest.json"] == 3
    assert len(events) == (6 if reflect else 3)
    assert all("responses" not in row and "stage3_prompts" not in row for row in events)
    assert not (group.parent / checkpoint_log.UPDATES).exists()
    stats = load_json(group.parent / "manifest.json")["performance"]
    assert stats["checkpoint_writes"] == len(events) and stats["checkpoint_seconds"] >= 0


def test_clean_resume_repairs_projections_without_rewriting_snapshot(run_case, monkeypatch):
    run, group, _ = run_case
    run()
    path = group / "predictions.jsonl"
    expected = path.read_bytes()
    path.unlink()
    original = io_utils._atomic_write

    def observe(target, text):
        assert target.name != "checkpoints.jsonl"
        original(target, text)

    monkeypatch.setattr(io_utils, "_atomic_write", observe)
    result, calls = run(resume=True)
    assert result["status"] == "completed" and not calls
    assert path.read_bytes() == expected


def crash_after_sync(run, monkeypatch, *, actions=None, at=2):
    append = checkpoint_log.append_jsonl
    count = 0

    def crash(path, event):
        nonlocal count
        append(path, event)
        count += 1
        if count == at:
            raise OSError("stop after fsync")

    with monkeypatch.context() as mp:
        mp.setattr(checkpoint_log, "append_jsonl", crash)
        with pytest.raises(OSError, match="stop after fsync"):
            run(actions=actions)


def test_torn_tail_resumes_frozen_stage_or_original_slot(run_case, monkeypatch):
    run, group, reflect = run_case
    crash_after_sync(run, monkeypatch)
    path = group.parent / checkpoint_log.UPDATES
    events = read_jsonl(path)
    assert len(events) == 2
    assert all(r["status"] == "pending" for r in read_jsonl(group / "checkpoints.jsonl"))
    with path.open("ab") as stream:
        stream.write(b'{"broken":"\xe4\xb8')
    result, calls = run(resume=True)
    assert not path.exists() and result["status"] == "completed"
    assert len(calls) == (4 if reflect else 3)
    if reflect:
        assert calls[0][-1]["content"] == events[1]["stage3_prompt"]
        manifest = load_json(group.parent / "manifest.json")
        assert len(manifest["usage_requests"]) == 6
        assert manifest["usage_all_attempts"]["total_tokens"] == 6 * events[0]["usage"]["total_tokens"]
    else:
        assert [len(messages) for messages in calls] == [1, 3, 5]
        assert read_jsonl(group / "checkpoints.jsonl")[:2] == events


@pytest.mark.parametrize("damage", ["json", "position", "payload", "duplicate"])
def test_corrupt_committed_record_rejected_before_rewrite(run_case, monkeypatch, damage):
    run, group, reflect = run_case
    crash_after_sync(run, monkeypatch)
    root = group.parent
    path = root / checkpoint_log.UPDATES
    first, second = read_jsonl(path)
    if damage == "json":
        with path.open("ab") as stream:
            stream.write(b'{"idx":\n')
    elif damage == "duplicate":
        io_utils.append_jsonl(path, second)
    else:
        if damage == "position":
            second["round" if reflect else "sample_id"] = 99
        elif reflect:
            del second["usage"]["total_tokens"]
        else:
            second["prediction"] = None
        io_utils.atomic_write_jsonl(path, [first, second])
    before = {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
    with pytest.raises(ValueError, match=checkpoint_log.UPDATES):
        run(resume=True)
    assert before == {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}


def test_snapshot_replaced_before_log_cleanup_does_not_repeat_failed_or_successful_work(
        run_case, monkeypatch):
    run, group, reflect = run_case
    path = group.parent / checkpoint_log.UPDATES
    unlink = Path.unlink

    def fail_cleanup(self, *args, **kwargs):
        if self == path and self.exists():
            raise OSError("log cleanup failed")
        return unlink(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", fail_cleanup)
        with pytest.raises(OSError, match="log cleanup failed"):
            run(actions={3 if reflect else 4: RuntimeError("retry")})
    assert path.exists()
    result, calls = run(resume=True)
    assert not path.exists() and result["status"] == "completed"
    assert len(calls) == (4 if reflect else 3)
    if reflect:
        usage = load_json(group.parent / "manifest.json")["usage_requests"]
        assert len(usage) == len({(r["round"], r["stage"]) for r in usage}) == 6
    else:
        assert [r["sample_id"] for r in read_jsonl(group / "checkpoints.jsonl")] == [1, 2, 3]


@pytest.mark.parametrize("mixed", [True, False])
def test_interruption_between_group_snapshots_preserves_usage_order_and_evidence(
        fixture, monkeypatch, mixed):
    project, roots = fixture
    opts = (mixed_args(roots, "--scope", "both", "--limit", "2") if mixed else
            tr.reflection_args(roots, "--scope", "both", "--limit", "2",
                               "--helpfulness-run", str(roots["helpfulness"]), "--workers", "3"))
    root = project / "output/trf_interaction/experiment"
    log = root / checkpoint_log.UPDATES
    original = io_utils._atomic_write

    def stop(path, text):
        original(path, text)
        if log.exists() and path == root / "self_reflection_all/checkpoints.jsonl":
            raise OSError("one group merged")

    with monkeypatch.context() as patch:
        patch.setattr(io_utils, "_atomic_write", stop)
        with pytest.raises(OSError, match="one group merged"):
            tr.runner.run(opts, client_factory=lambda **_: Client())
    events = read_jsonl(log)
    assert len(events) == 9
    assert read_jsonl(root / "self_reflection_disagree/checkpoints.jsonl")[1]["status"] == "pending"
    monkeypatch.setattr(tr.runner, "require_credentials", lambda *_: pytest.fail("unexpected call"))
    assert not tr.runner.run(tr.resume_args())["has_errors"]
    manifest = load_json(root / "manifest.json")
    usage = manifest["reflection_usage"] if mixed else manifest
    assert usage["usage_all_attempts"]["total_tokens"] == 45
    assert usage["usage_requests"] == [
        {k: e[k] for k in ("group", "idx", "round", "stage", "usage")} for e in events]
    assert not log.exists()


@pytest.mark.parametrize("module", [ts, hs])
def test_offline_voting_reads_durable_log_without_changing_source(module, fixture, monkeypatch):
    project, roots = fixture
    if module is ts:
        opts = ts.args(roots, "--samples", "3")
        client = ts.SamplingClient
    else:
        hs.save_source(roots["helpfulness"])
        opts = hs.args(roots["helpfulness"], "--samples", "3")
        client = hs.FakeClient
        monkeypatch.setattr(hs.runner, "PROJECT_ROOT", project)
    monkeypatch.setattr(module.sampling_runner, "require_credentials", lambda *_: ("fake", "offline"))
    crash_after_sync(lambda **_: module.runner.run(opts, client_factory=lambda **_: client()),
                     monkeypatch, at=3)
    root = project / "output" / module.runner.__package__ / opts.run_id
    before = {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
    result = module.runner.run(module.runner.parse_args([
        "--run-id", "revote", "--reaggregate-from", str(root)]))
    group = Path(result["run_root"]) / "multi_sample_all"
    assert (group / "checkpoints.jsonl").read_bytes() == (root / checkpoint_log.UPDATES).read_bytes()
    assert before == {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
