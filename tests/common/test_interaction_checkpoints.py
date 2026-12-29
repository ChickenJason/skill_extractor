"""Incremental persistence through the TRF and Helpfulness entry points."""

from collections import Counter
from pathlib import Path

import pytest
from common import checkpoint_log, io_utils
from common.io_utils import load_json, read_jsonl
from common.qwen_client import QwenRequestError
from common.run_contract import (
    bind_checkpoint,
    checkpoint_identity,
    require_run_header,
    revision_config,
)

from tests import test_helpfulness_reflection as hr
from tests import test_helpfulness_sampling as hs
from tests import test_trf_reflection as tr
from tests import test_trf_sampling as ts
from tests.run_fixtures import comparable_bytes, with_extra_field
from tests.test_trf_interaction import Client
from tests.test_trf_interaction import args as mixed_args

fixture = tr.fixture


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


def test_run_and_snapshot_field_sets_are_checked_before_resume(run_case):
    from common.revision_prompts import freeze_revision_pack

    run, group, reflect = run_case
    run()
    path = group.parent / "manifest.json"
    original = load_json(path)
    mode, branch = original["mode"], original["branch"]
    require_run_header(original, mode, branch)
    for layer in ((), ("settings",), ("sources", branch)):
        for field in ("schema_version", "offline_reaggregation", "prompt_schema", "future"):
            damaged = with_extra_field(original, layer, field)
            with pytest.raises(ValueError, match=field):
                require_run_header(damaged, mode, branch)
            io_utils.atomic_write_json(path, damaged)
            with pytest.raises(ValueError, match=field):
                run(resume=True)
    if reflect:
        assert original["groups"] == [group.name]
        assert original["settings"]["reflection_workspace"] == "latest"
        for field, error in (("groups", "groups"), ("reflection_workspace", "reflection workspace")):
            damaged = {**original, "settings": original["settings"].copy()}
            target = damaged if field == "groups" else damaged["settings"]
            del target[field]
            damaged["config_sha256"] = checkpoint_identity(damaged)
            io_utils.atomic_write_json(path, damaged)
            with pytest.raises(ValueError, match=error):
                run(resume=True)
        damaged = with_extra_field(original, ("settings",), "revision_memory", revision_config())
        io_utils.atomic_write_json(path, damaged)
        with pytest.raises(ValueError, match="revision_memory"):
            run(resume=True)
    else:
        assert original["run_kind"] == "online" and "reaggregation_source" not in original
        assert original["config_sha256"] != checkpoint_identity({**original, "run_kind": "offline_reaggregation"})
        missing_kind = original.copy()
        del missing_kind["run_kind"]
        missing_kind["config_sha256"] = checkpoint_identity(missing_kind)
        missing_kind["round_sha256"] = io_utils.sha256_json([missing_kind["config_sha256"], missing_kind["round"]])
        io_utils.atomic_write_json(path, missing_kind)
        with pytest.raises(ValueError, match="run_kind"):
            run(resume=True)
        for field, value in (("reaggregation_source", {}), ("run_kind", "other")):
            damaged = with_extra_field(original, (), field, value)
            io_utils.atomic_write_json(path, damaged)
            with pytest.raises(ValueError, match=field):
                run(resume=True)
    io_utils.atomic_write_json(path, original)
    snapshot_path = group.parent / "input_snapshot.json"
    snapshot = load_json(snapshot_path)
    assert set(snapshot) == {"records"}
    for field, value in (("revision_prompt_pack", freeze_revision_pack()), ("parser_version", 1), ("future", True)):
        # The digest covers records only, so adding a top-level key keeps it valid.
        io_utils.atomic_write_json(snapshot_path, {**snapshot, field: value})
        error = "revision prompt pack" if reflect and field == "revision_prompt_pack" else "snapshot"
        with pytest.raises(ValueError, match=error):
            run(resume=True)
    io_utils.atomic_write_json(snapshot_path, snapshot)
    assert not run(resume=True)[1]


def test_failed_response_keeps_raw_text_and_retry_history(run_case):
    run, group, reflect = run_case
    path = group.parent / "failed_responses.jsonl"
    raw = '  {\n  "annotated_sentence": "Use<skill>SQL</skill> ."}\n '
    result, _ = run(actions={4: raw})
    assert result["has_errors"]
    entry, = read_jsonl(path)
    manifest = load_json(group.parent / "manifest.json")
    source = load_json(group.parent / "input_snapshot.json")["records"][0]
    assert entry["run_id"] == manifest["run_id"] and entry["branch"] == manifest["branch"]
    assert entry["group"] == group.name and entry["idx"] == source["idx"]
    assert entry["sentence"] == source["sentence"] and entry["raw_response"] == raw
    assert entry["round" if reflect else "sample_id"] == 2
    assert entry["stage"] == "stage3" and entry["status"] == "format_error"
    assert entry["error"]["message"] == "Stage 3 reconstruction has an insertion or deletion"
    for name in ("predictions.jsonl", "statuses.jsonl", "checkpoints.jsonl"):
        text = (group / name).read_text(encoding="utf-8")
        assert "raw_response" not in text and "Use<skill>SQL" not in text

    with path.open("ab") as stream:
        stream.write(b'{"broken":')
    result, _ = run(resume=True, actions={1 if reflect else 2: "again fake-secret"})
    assert result["has_errors"]
    first, second = read_jsonl(path)
    assert first == entry and second["round" if reflect else "sample_id"] == 2
    assert "fake" not in second["raw_response"] and "<redacted>" in second["raw_response"]
    history = path.read_bytes()
    assert not run(resume=True)[0]["has_errors"]
    assert path.read_bytes() == history


def test_only_rejected_stage2_responses_are_logged(run_case):
    run, group, reflect = run_case
    path = group.parent / "failed_responses.jsonl"
    result, _ = run(actions={1: "invalid stage two"})
    if not reflect and group.parent.parent.name == "trf_interaction":
        # TRF sampling passes Stage 2 through without validation.
        assert not result["has_errors"] and not path.exists()
        return
    assert result["has_errors"]
    entry, = read_jsonl(path)
    assert entry["stage"] == "stage2" and entry["raw_response"] == "invalid stage two"


def test_request_without_reply_creates_no_response_log(run_case):
    run, group, _ = run_case
    assert run(actions={2: TimeoutError("timeout")})[0]["has_errors"]
    assert not (group.parent / "failed_responses.jsonl").exists()


def test_request_error_after_reply_preserves_response(run_case):
    run, group, _ = run_case
    error = QwenRequestError("bad usage", attempts=1, retriable=False, response_content="model reply")
    assert run(actions={1: error})[0]["has_errors"]
    entry, = read_jsonl(group.parent / "failed_responses.jsonl")
    assert entry["status"] == "request_error" and entry["stage"] == "stage2"
    assert entry["raw_response"] == "model reply" and entry["error"]["message"] == "bad usage"


def test_mixed_trf_reflection_logs_rejected_response(fixture):
    _, roots = fixture
    opts = mixed_args(roots, "--scope", "all", "--limit", "1", "--variant", "all")
    result = tr.runner.run(opts, client_factory=lambda **_: Client({4: "bad reflection"}))
    assert result["has_errors"]
    entry, = read_jsonl(Path(result["run_root"]) / "failed_responses.jsonl")
    assert entry["group"] == "self_reflection_all" and entry["round"] == 1
    assert entry["stage"] == "stage3" and entry["raw_response"] == "bad reflection"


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
    assert len(calls) == (4 if reflect else 6)
    for name in ("checkpoints.jsonl", "predictions.jsonl", "statuses.jsonl"):
        assert writes[name] == 2
    assert writes["manifest.json"] == 3
    assert len(events) == (4 if reflect else 3)
    assert all("responses" not in row and "stage3_prompts" not in row for row in events)
    assert not (group.parent / checkpoint_log.UPDATES).exists()
    assert not (group.parent / "failed_responses.jsonl").exists()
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


def test_replay_does_not_duplicate_failed_responses(run_case, monkeypatch):
    run, group, reflect = run_case
    crash_after_sync(run, monkeypatch, actions={2: "invalid reply"}, at=2 if reflect else 1)
    path = group.parent / "failed_responses.jsonl"
    entry, = read_jsonl(path)
    assert entry["raw_response"] == "invalid reply"
    assert not run(resume=True)[0]["has_errors"]
    assert read_jsonl(path) == [entry]


def test_torn_tail_resumes_frozen_stage_or_original_slot(run_case, monkeypatch):
    run, group, reflect = run_case
    crash_after_sync(run, monkeypatch, at=1 if reflect else 2)
    path = group.parent / checkpoint_log.UPDATES
    events = read_jsonl(path)
    assert len(events) == (1 if reflect else 2)
    assert all(r["status"] == "pending" for r in read_jsonl(group / "checkpoints.jsonl"))
    with path.open("ab") as stream:
        stream.write(b'{"broken":"\xe4\xb8')
    result, calls = run(resume=True)
    assert not path.exists() and result["status"] == "completed"
    assert len(calls) == (3 if reflect else 2)
    if reflect:
        assert calls[0][-1]["content"] == events[0]["stage3_prompt"]
        manifest = load_json(group.parent / "manifest.json")
        assert len(manifest["usage_requests"]) == 4
        assert manifest["usage_all_attempts"]["total_tokens"] == 4 * events[0]["usage"]["total_tokens"]
    else:
        assert [len(messages) for messages in calls] == [1, 3]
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
            run(actions={2 if reflect else 3: TimeoutError("retry")})
    assert path.exists()
    result, calls = run(resume=True)
    assert not path.exists() and result["status"] == "completed"
    assert len(calls) == (3 if reflect else 2)
    if reflect:
        usage = load_json(group.parent / "manifest.json")["usage_requests"]
        assert len(usage) == len({(r["round"], r["stage"]) for r in usage}) == 4
    else:
        assert [r["sample_id"] for r in read_jsonl(group / "checkpoints.jsonl")] == [1, 2, 3]


@pytest.mark.parametrize("mixed", [True, False])
@pytest.mark.parametrize("workspace", [None, "revision_focus"])
def test_interruption_between_group_snapshots_preserves_usage_order_and_evidence(
        fixture, monkeypatch, mixed, workspace):
    project, roots = fixture
    opts = (mixed_args(roots, "--scope", "both", "--limit", "2") if mixed else
            tr.reflection_args(roots, "--scope", "both", "--limit", "2",
                               "--helpfulness-run", str(roots["helpfulness"]), "--workers", "3"))
    opts.reflection_workspace = workspace
    rounds = 2 if workspace else 1
    opts.reflection_rounds = rounds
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
    assert len(events) == 6 * rounds
    assert read_jsonl(root / "self_reflection_disagree/checkpoints.jsonl")[1]["status"] == "pending"
    monkeypatch.setattr(tr.runner, "require_credentials", lambda *_: pytest.fail("unexpected call"))
    assert not tr.runner.run(tr.resume_args())["has_errors"]
    manifest = load_json(root / "manifest.json")
    usage = manifest["reflection_usage"] if mixed else manifest
    assert usage["usage_all_attempts"]["total_tokens"] == 30 * rounds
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
    assert saved["run_kind"] == "offline_reaggregation" and "offline_reaggregation" not in saved
    assert saved["reaggregation_source"]["recovered_interruption"] is True
    args = module.runner.parse_args(["--run-id", "revote", "--resume"])
    require_run_header(saved, "multi_sample", saved["branch"])
    for layer in ((), ("settings",), ("reaggregation_source",)):
        for field in ("offline_reaggregation", "future"):
            damaged = with_extra_field(saved, layer, field)
            io_utils.atomic_write_json(header, damaged)
            with pytest.raises(ValueError, match=field):
                module.runner.run(args)
    for field in ("run_kind", "reaggregation_source"):
        damaged = saved.copy()
        del damaged[field]
        damaged["config_sha256"] = checkpoint_identity(damaged)
        damaged["round_sha256"] = io_utils.sha256_json([damaged["config_sha256"], damaged["round"]])
        io_utils.atomic_write_json(header, damaged)
        with pytest.raises(ValueError, match=field):
            module.runner.run(args)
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
def test_auto_dispatch_rechecks_sampling_header_under_lock(fixture, monkeypatch, mode):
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
    from common import reflection_runner, sampling
    for module in (tr.runner, reflection_runner, sampling):
        monkeypatch.setattr(module, "load_json", observe)
    assert not tr.runner.run(resume)["has_errors"]
    assert len(reads) == (2 if mode == "multi_sample" else 1)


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
            if len(messages) in (5, 7):
                response.update(damage)
            return response

    options = mixed_args(roots, "--limit", "1", "--variant", mode, "--scope", "all")
    result = tr.runner.run(options, client_factory=lambda **_: Malformed())
    assert result["has_errors"] and result["usage_all_attempts"]["total_tokens"] >= 0
    assert not tr.runner.run(tr.resume_args(), client_factory=lambda **_: Client())["has_errors"]


def test_reflection_rejects_bad_usage_before_recording_success():
    from unittest.mock import Mock

    from common.reflection_executor import run_reflection_step

    api = Mock()
    api.chat.return_value = {"content": "ok", "usage": {"total_tokens": -1}}
    result = run_reflection_step(api, {"stage": "stage2", "messages": []}, {"temperature": 0, "max_tokens": 8})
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
    message = "checkpoint_progress" if damage == "missing" else "checkpoint progress"
    with pytest.raises(ValueError, match=message):
        run(resume=True)
    assert not missing.exists()
