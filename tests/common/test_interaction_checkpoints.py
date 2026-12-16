"""Incremental persistence through the TRF and Helpfulness entry points."""

from collections import Counter
from pathlib import Path

import pytest

from tests.run_fixtures import comparable_bytes

from tests import test_trf_sampling as ts, test_helpfulness_sampling as hs
from tests import test_trf_reflection as tr, test_helpfulness_reflection as hr
from tests.test_trf_interaction import fixture, args as mixed_args, Client
from common import checkpoint_log, io_utils
from common.run_contract import bind_checkpoint, checkpoint_identity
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
    assert comparable_bytes(group / "checkpoints.jsonl") == comparable_bytes(root / checkpoint_log.UPDATES)
    assert before == {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
    header = group.parent / "manifest.json"
    saved = load_json(header)
    del saved["offline_reaggregation"]
    io_utils.atomic_write_json(header, saved)
    with pytest.raises(ValueError, match="Frozen configuration changed"):
        module.runner.run(module.runner.parse_args(["--run-id", "revote", "--resume"]))
    assert before == {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}


@pytest.mark.parametrize("damage", ["other_run", "updated_log", "settings", "unbound", "span"])
def test_checkpoint_ownership_and_span_before_repair(run_case, monkeypatch, damage):
    run, group, _ = run_case
    root = group.parent
    if damage == "updated_log":
        crash_after_sync(run, monkeypatch)
        path = root / checkpoint_log.UPDATES
    else:
        run()
        path = group / "checkpoints.jsonl"
    manifest = load_json(root / "manifest.json")
    rows = read_jsonl(path)
    row = rows[0]
    row.pop("checkpoint_sha256")
    if damage == "settings":
        manifest["settings"]["generation"]["max_tokens"] += 1
        io_utils.atomic_write_json(root / "manifest.json", manifest)
    else:
        if damage == "span":
            row["prediction"] = {"has_skill": True, "spans": [
                {"start": 100000, "end": 100005, "text": "wrong"}]}
        else:
            manifest["run_id"] = "other"
        if damage != "unbound":
            rows[0] = bind_checkpoint(row, checkpoint_identity(manifest), group.name)
        io_utils.atomic_write_jsonl(path, rows)
    (group / "statuses.jsonl").unlink(missing_ok=True)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        run(resume=True)
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("entry", ["resume", "revote"])
def test_other_experts_samples_rejected_for_identical_sentence_and_slots(fixture, monkeypatch, entry):
    project, roots = fixture
    hs.save_source(roots["helpfulness"])
    monkeypatch.setattr(hs.runner, "PROJECT_ROOT", project)
    for module in (ts, hs):
        monkeypatch.setattr(module.sampling_runner, "require_credentials", lambda *_: ("fake", "offline"))
    trf = ts.runner.run(ts.args(roots, "--samples", "2"), client_factory=lambda **_: ts.SamplingClient())
    helpfulness = hs.runner.run(hs.args(roots["helpfulness"], "--samples", "2"),
                                client_factory=lambda **_: hs.FakeClient())
    left, right = ts.output(trf), hs.group(helpfulness)
    assert read_jsonl(left / "predictions.jsonl")[0]["sentence"] == read_jsonl(
        right / "predictions.jsonl")[0]["sentence"]
    (left / "checkpoints.jsonl").write_bytes((right / "checkpoints.jsonl").read_bytes())
    before = {p: p.read_bytes() for p in left.parent.rglob("*") if p.is_file()}
    options = ts.resume_args() if entry == "resume" else ts.runner.parse_args([
        "--run-id", "revote", "--reaggregate-from", str(left.parent)])
    with pytest.raises(ValueError, match="checkpoint identity"):
        ts.runner.run(options)
    assert before == {p: p.read_bytes() for p in left.parent.rglob("*") if p.is_file()}
    assert not (left.parent.parent / "revote").exists()


@pytest.mark.parametrize("module,name", [
    (module, name) for module in (ts, hs, tr, hr)
    for name in ("predictions.jsonl", "statuses.jsonl", "process.jsonl")
    if name != "process.jsonl" or module in (tr, hr)
])
def test_replaced_source_results_fail_before_new_run(fixture, monkeypatch, module, name):
    project, roots = fixture
    if module in (ts, tr):
        source = roots["trf"]
        options = ts.args(roots) if module is ts else tr.reflection_args(roots)
    else:
        source = roots["helpfulness"]
        hs.save_source(source)
        hr.add_conversations(source)
        options = module.args(source)
        monkeypatch.setattr(module.runner, "PROJECT_ROOT", project)
    rows = read_jsonl(source / name)
    row = next(item for item in rows if item["idx"] == 1)
    if name == "predictions.jsonl":
        row["prediction"] = {"has_skill": False, "spans": []}
    elif name == "process.jsonl":
        row["responses"]["stage1"]["content"] += " changed"
    else:
        row["status"] = "pending"
    io_utils.atomic_write_jsonl(source / name, rows)
    with pytest.raises(ValueError, match="Published result"):
        module.runner.run(options, preview=True)
    assert not (project / "output" / module.runner.__package__ / ".previews" / options.run_id).exists()


@pytest.mark.parametrize("unfinished", [False, True])
@pytest.mark.parametrize("damage", ["unbound", "usage"])
def test_mixed_resume_validates_evidence_before_any_reflection_repair(fixture, monkeypatch, unfinished, damage):
    project, roots = fixture
    root = project / "output/trf_interaction/experiment"

    def start(**_):
        tr.runner.run(mixed_args(roots, "--scope", "both", "--limit", "2"),
                      client_factory=lambda **_: Client())

    if unfinished:
        crash_after_sync(start, monkeypatch)
        assert (root / checkpoint_log.UPDATES).exists()
    else:
        start()
    missing = root / "self_reflection_all/statuses.jsonl"
    missing.unlink()
    log = root / "evidence_all/attempts.jsonl"
    original = log.read_bytes()
    if damage == "unbound":
        log.write_bytes(original + b'{"idx":1}\n')
    else:
        rows = read_jsonl(log)
        row = rows[-1]
        row.pop("checkpoint_sha256")
        row["responses"]["stage4"]["usage"]["total_tokens"] = "invalid"
        identity = load_json(root / "manifest.json")["config_sha256"]
        rows[-1] = bind_checkpoint(row, identity, log.parent.name)
        io_utils.atomic_write_jsonl(log, rows)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with monkeypatch.context() as patch:
        patch.setattr(io_utils, "_atomic_write", lambda *_: pytest.fail("premature publication"))
        patch.setattr(tr.runner, "require_credentials", lambda *_: pytest.fail("premature request"))
        message = "checkpoint identity" if damage == "unbound" else "invalid response metadata"
        with pytest.raises(ValueError, match=message):
            tr.runner.run(tr.resume_args())
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    log.write_bytes(original)
    assert not tr.runner.run(tr.resume_args(), client_factory=lambda **_: Client())["has_errors"]
    assert missing.is_file() and not (root / checkpoint_log.UPDATES).exists()


@pytest.mark.parametrize("mode", ["all", "evidence", "self_reflection", "multi_sample"])
def test_auto_dispatch_reads_run_header_once(fixture, monkeypatch, mode):
    _, roots = fixture
    monkeypatch.setattr(ts.sampling_runner, "require_credentials", lambda *_: ("fake", "offline"))
    if mode == "multi_sample":
        opts, resume, client = ts.args(roots), ts.resume_args(), ts.SamplingClient
    elif mode == "self_reflection":
        opts, resume, client = tr.reflection_args(roots), tr.resume_args(), tr.ReflectionClient
    else:
        opts = mixed_args(roots, "--variant", mode, "--scope", "all", "--limit", "1")
        resume, client = tr.resume_args(), Client
    root = Path(tr.runner.run(opts, client_factory=lambda **_: client())["run_root"])
    reads = []
    def observe(path):
        if path == root / "manifest.json":
            reads.append(path)
        return load_json(path)
    from trf_interaction import reflection_runner, sampling
    for module in (tr.runner, reflection_runner, sampling):
        monkeypatch.setattr(module, "load_json", observe)
    assert not tr.runner.run(resume)["has_errors"]
    assert len(reads) == 1


@pytest.mark.parametrize("invalid", [None, [], {"file.jsonl": "bad"}])
def test_malformed_publication_metadata_never_compacts_mixed_run(fixture, monkeypatch, invalid):
    project, roots = fixture
    root = project / "output/trf_interaction/experiment"
    opts = mixed_args(roots, "--scope", "both", "--limit", "2")
    crash_after_sync(lambda **_: tr.runner.run(opts, client_factory=lambda **_: Client()), monkeypatch)
    assert (root / checkpoint_log.UPDATES).is_file()
    path = root / "manifest.json"
    io_utils.atomic_write_json(path, {**load_json(path), "results_sha256": invalid})
    monkeypatch.setattr(io_utils, "_atomic_write", lambda *_: pytest.fail("unexpected write"))
    with pytest.raises(ValueError, match="results_sha256"):
        tr.runner.run(tr.resume_args())
    assert (root / checkpoint_log.UPDATES).is_file()


@pytest.mark.parametrize("mode", ["evidence", "all"])
@pytest.mark.parametrize("damage", [{"usage": {"total_tokens": -1}}, {"latency_ms": float("inf")},
                                    {"usage": []}, {"content": None}])
def test_bad_evidence_metadata_is_retryable(fixture, mode, damage):
    _, roots = fixture

    class Malformed(Client):
        def chat(self, messages, **kwargs):
            response = super().chat(messages, **kwargs)
            if len(messages) == 7:
                response.update(damage)
            return response

    options = mixed_args(roots, "--limit", "1", "--variant", mode, "--scope", "all")
    result = tr.runner.run(options, client_factory=lambda **_: Malformed())
    assert result["has_errors"] and result["usage_all_attempts"]["total_tokens"] >= 0
    assert not tr.runner.run(tr.resume_args(), client_factory=lambda **_: Client())["has_errors"]


def test_reflection_rejects_bad_usage_before_recording_success():
    from trf_interaction.AskQwen_interaction import run_reflection_step
    from unittest.mock import Mock

    api = Mock()
    api.chat.return_value = {"content": "ok", "usage": {"total_tokens": -1}}
    result = run_reflection_step(api, {"stage": "stage1", "messages": []}, {"temperature": 0, "max_tokens": 8})
    assert result["status"] == "format_error" and "usage" not in result


@pytest.mark.parametrize("replay", [False, True])
def test_old_snapshot_cannot_undo_published_progress(run_case, monkeypatch, replay):
    run, group, _ = run_case
    crash_after_sync(run, monkeypatch)
    path = group / "checkpoints.jsonl"
    log = group.parent / checkpoint_log.UPDATES
    initial, partial = path.read_bytes(), log.read_bytes()
    assert run(resume=True)[0]["status"] == "completed"
    path.write_bytes(initial)
    if replay:
        log.write_bytes(partial)
    before = {p: p.read_bytes() for p in group.parent.rglob("*") if p.is_file()}
    monkeypatch.setattr(io_utils, "_atomic_write", lambda *_: pytest.fail("rewrote a regressed run"))
    with pytest.raises(ValueError, match="checkpoint progress"):
        run(resume=True)
    assert before == {p: p.read_bytes() for p in group.parent.rglob("*") if p.is_file()}


def test_shorter_evidence_log_blocks_mixed_recovery(fixture, monkeypatch):
    project, roots = fixture
    tr.runner.run(mixed_args(roots, "--scope", "both", "--limit", "2"), client_factory=lambda **_: Client())
    root = project / "output/trf_interaction/experiment"
    log = root / "evidence_all/attempts.jsonl"
    rows = read_jsonl(log)
    assert rows
    io_utils.atomic_write_jsonl(log, rows[:-1])
    missing = root / "self_reflection_all/statuses.jsonl"
    missing.unlink()
    monkeypatch.setattr(tr.runner, "require_credentials", lambda *_: pytest.fail("unexpected request"))
    with pytest.raises(ValueError, match="checkpoint progress"):
        tr.runner.run(tr.resume_args())
    assert not missing.exists()


@pytest.mark.parametrize("damage", ["missing", "invalid"])
def test_resume_requires_published_progress_before_repair(run_case, monkeypatch, damage):
    run, group, _ = run_case
    run()
    path = group.parent / "manifest.json"
    manifest = load_json(path)
    if damage == "missing":
        manifest.pop("checkpoint_progress")
    else:
        manifest["checkpoint_progress"][group.name][0] = True
    io_utils.atomic_write_json(path, manifest)
    missing = group / "statuses.jsonl"
    missing.unlink()
    monkeypatch.setattr(io_utils, "_atomic_write", lambda *_: pytest.fail("unexpected repair"))
    with pytest.raises(ValueError, match="checkpoint progress"):
        run(resume=True)
    assert not missing.exists()
