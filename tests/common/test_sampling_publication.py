"""Exercise both sampling entry points with real temporary runs and offline replies."""

from collections import Counter, deque
import json
from unittest.mock import Mock

import pytest

from common import checkpoint_log, io_utils, run_contract, sampling, sampling_lifecycle as lifecycle
from common.consensus import aggregation
from common.io_utils import atomic_write_json, atomic_write_jsonl, load_json, read_jsonl, sha256_json
from tests.common.consensus_cases import CASES, SENTENCE, prediction
from tests.common.test_sampling_fallback import branch, fixture  # noqa: F401
from tests.run_fixtures import publish_results, rebind_sampling_inputs
from tests.test_trf_consensus_voting import file_hashes


def snapshot(root):
    return {name: (digest, (root / name).stat().st_mtime_ns)
            for name, digest in file_hashes(root).items()}


def offline(module, root):
    return module.runner.run(module.runner.parse_args([
        "--run-id", "derived", "--reaggregate-from", str(root),
    ]))


@pytest.fixture
def calls(monkeypatch):
    spies = {}
    for module, name in ((lifecycle, "project"), (lifecycle, "aggregate_consensus"),
                         (aggregation, "compute_sample_weights"), (lifecycle, "summary")):
        spies[name] = Mock(wraps=getattr(module, name))
        monkeypatch.setattr(module, name, spies[name])

    def counts():
        result = (Counter(call.args[0]["idx"] for call in spies["project"].call_args_list),
                  spies["aggregate_consensus"].call_count, spies["compute_sample_weights"].call_count,
                  spies["summary"].call_count)
        for spy in spies.values():
            spy.reset_mock()
        return result

    return counts


def case_run(branch, monkeypatch, answers, *, workers=1, unavailable=()):
    """Use fixed local predictions, preserving the real scheduler, checkpoints and publication."""
    from common.initial_assessment import build_initial_prompt
    module, source, opts, client, _ = branch
    opts.limit, opts.samples, opts.workers = len(answers), 5, workers
    template = load_json(source / "prompts/records.json")[0]
    prompts = [dict(template, idx=idx, sentence=SENTENCE) for idx in reversed(answers)]
    for record in prompts:
        record["prompts"]["stage1"] = build_initial_prompt(record)
    atomic_write_json(source / "prompts/records.json", prompts)
    manifest = load_json(source / "manifest.json")
    manifest["input_sha256"] = sha256_json(run_contract.inference_inputs(prompts))
    atomic_write_json(source / "manifest.json", manifest)
    atomic_write_jsonl(source / "predictions.jsonl", [
        dict(idx=i, sentence=SENTENCE, prediction=None if i in unavailable else prediction([]))
        for i in answers])
    atomic_write_jsonl(source / "statuses.jsonl", [
        dict(idx=i, status="pending" if i in unavailable else "complete", error=None) for i in answers])
    publish_results(source)
    replies = {i: deque(values) for i, values in answers.items()}

    def respond(_, record, *args, **kwargs):
        spans = replies[record["idx"]].popleft()
        if spans is None:
            return dict(status="request_error", prediction=None,
                        error=dict(stage="stage1", type="TimeoutError", message="timeout"))
        return dict(status="complete", prediction=prediction(spans), error=None)

    monkeypatch.setattr(module.sampling_runner, "run_conversation", respond)
    return module.runner.run(opts, client_factory=lambda **_: client())


def test_low_overlap_variants_resolve_by_consensus_in_both_branches(branch, monkeypatch):
    module, _, _, _, root = branch
    run = case_run(branch, monkeypatch, {i: CASES[i].answers for i in (202, 282)})
    assert run["summary"]["final_sources"] == {"consensus": 2}
    audits = read_jsonl(root / lifecycle.GROUP / "voting_audit.jsonl")
    for row in audits:
        assert row["consensus_status"] == "accepted" and not row["fallback_used"]
        assert row["weighting_applied"]
        assert CASES[row["idx"]].winner in {
            (s["start"], s["end"]) for s in row["accepted_span_details"]
            if s["accepted_by"] == "weighted_cluster"
        }
    derived = offline(module, root)
    assert derived["summary"]["final_sources"] == run["summary"]["final_sources"]
    assert read_jsonl(root.parent / "derived" / lifecycle.GROUP / "voting_audit.jsonl") == audits


def test_s15_check_each_source_or_frozen_task_once(branch, monkeypatch):
    from helpfulness_inference import core

    module, source, opts, client, root = branch
    prompts = load_json(source / "prompts/records.json")
    all_indexes = sorted(row["idx"] for row in prompts)
    helpful = load_json(source / "manifest.json")["branch"] == "helpfulness"
    validate = Mock(wraps=lifecycle.validate_prompt)
    task = Mock(wraps=core.validate_frozen_task)
    monkeypatch.setattr(lifecycle, "validate_prompt", validate)
    monkeypatch.setattr(core, "validate_frozen_task", task)

    def checked(indexes):
        assert [c.args[0]["idx"] for c in validate.call_args_list] == indexes
        assert task.call_count == (len(indexes) if helpful else 0)
        validate.reset_mock()
        task.reset_mock()

    module.runner.run(opts, preview=True)
    checked(all_indexes)
    module.runner.run(opts, client_factory=lambda **_: client())
    checked(all_indexes)
    frozen = load_json(root / "input_snapshot.json")["records"]
    assert frozen[0]["prompts"] == next(r["prompts"] for r in prompts if r["idx"] == 1)
    module.runner.run(module.resume_args())
    checked([1])
    offline(module, root)
    checked([1])


@pytest.mark.parametrize("fault", ["stage", "example", "sentence", "prediction", "null", "status"])
def test_s16_validate_source_beyond_limit_and_frozen_inputs(branch, monkeypatch, fault):
    module, source, opts, client, root = branch
    module.runner.run(opts, client_factory=lambda **_: client())
    monkeypatch.setattr(module.sampling_runner, "require_credentials", lambda *_: pytest.fail("online"))
    prompts = load_json(source / "prompts/records.json")
    frozen = load_json(root / "input_snapshot.json")
    outside = next(row for row in prompts if row["idx"] > 1)
    selected = frozen["records"][0]
    if fault == "stage":
        for record in (outside, selected):
            record["prompts"]["stage4"] = "extra"
        error = "three-stage"
    elif fault == "example":
        for record in (outside, selected):
            demo = record["retrieval"]["demonstrations"][0]
            if "trfs" in demo:
                demo["trfs"][0].pop("word")
            else:
                demo["pseudo_annotation"]["spans"][0]["text"] = ""
        error = "example"
    else:
        file = "statuses.jsonl" if fault == "status" else "predictions.jsonl"
        rows = read_jsonl(source / file)
        query = next(row for row in rows if row["idx"] == outside["idx"])
        if fault == "sentence":
            outside["sentence"] = query["sentence"] = selected["sentence"] = None
            error = "sentence"
        elif fault == "prediction":
            query.pop("prediction")
            selected.pop("baseline_prediction")
            error = "baseline prediction"
        elif fault == "null":
            query["prediction"] = selected["baseline_prediction"] = None
            error = "Prediction"
        else:
            query["status"] = selected["baseline_status"] = "invalid"
            error = "[Bb]aseline"
        atomic_write_jsonl(source / file, rows)

    rebind_sampling_inputs(source, prompts, root, frozen)
    before = snapshot(root)
    opts.run_id = "new"
    for action in (lambda: module.runner.run(opts), lambda: module.runner.run(module.resume_args()),
                   lambda: offline(module, root)):
        with pytest.raises(ValueError, match=error):
            action()
    assert not (root.parent / "new").exists() and not (root.parent / "derived").exists()
    assert snapshot(root) == before


def test_s13_one_config_read_and_conversion_per_operation(branch, monkeypatch, tmp_path):
    from common.consensus import config as rules

    module, _, _, _, root = branch
    config = rules.load_consensus_config()
    path = tmp_path / "consensus.json"
    atomic_write_json(path, config)
    monkeypatch.setattr(rules, "CONFIG", path)
    reads = Mock(wraps=rules.load_consensus_config)
    prepare = Mock(wraps=rules._prepare_rules)
    settings = Mock(wraps=sampling._validate_settings)
    for obj, name, mock in ((rules, "load_consensus_config", reads), (rules, "_prepare_rules", prepare),
                            (sampling, "_validate_settings", settings)):
        monkeypatch.setattr(obj, name, mock)
    case_run(branch, monkeypatch, {i: CASES[i].answers for i in (55, 901)}, workers=4)
    assert reads.call_count == prepare.call_count == settings.call_count == 1
    module.runner.run(module.resume_args())
    assert reads.call_count == prepare.call_count == settings.call_count == 2
    offline(module, root)
    assert reads.call_count == prepare.call_count == settings.call_count == 3
    config["aggregation"]["cluster_iou"] = 0.11
    atomic_write_json(path, config)
    before = snapshot(root)
    with pytest.raises(ValueError, match="Consensus"):
        module.runner.run(module.resume_args())
    assert reads.call_count == prepare.call_count == 4 and before == snapshot(root)


@pytest.mark.parametrize("workers", [1, 4])
def test_s01_s02_one_vote_per_sentence_and_read_only_resume(branch, monkeypatch, calls, workers):
    module, _, _, _, root = branch
    initial = case_run(branch, monkeypatch, {i: CASES[i].answers for i in (55, 901)}, workers=workers)
    expected = ({55: 1, 901: 1}, 2, 1, 1)
    first = calls()
    audit = read_jsonl(root / lifecycle.GROUP / "voting_audit.jsonl")
    assert [(r["idx"], r["weighting_applied"]) for r in audit] == [(55, True), (901, False)]
    assert initial["summary"]["final_sources"] == {"consensus": 2}
    before = snapshot(root)
    writer = Mock(wraps=io_utils._atomic_write)
    monkeypatch.setattr(io_utils, "_atomic_write", writer)
    monkeypatch.setattr(module.sampling_runner, "require_credentials", lambda *_: pytest.fail("online"))
    resumed = []
    for _ in range(2):
        assert module.runner.run(module.resume_args()) == initial
        resumed.append(calls())
    assert [first, *resumed] == [expected] * 3
    writer.assert_not_called()
    assert snapshot(root) == before


def _inject_retired_sampling_field(module, root, field):

    path = root / "manifest.json"
    manifest = load_json(path)
    name = manifest["branch"]
    settings = manifest["settings"]
    assert {"schema_version", "parser_version", "voting_version", "offline_reaggregation"}.isdisjoint(manifest)
    assert manifest["run_kind"] == "online" and "reaggregation_source" not in manifest
    assert "prompt_schema" not in settings
    assert field not in settings
    sampling.check_settings(settings, name)
    settings[field] = "skill-span-exact-first-v2" if field == "consensus_schema" else "slot-attempts-v1"
    manifest["config_sha256"] = run_contract.checkpoint_identity(manifest)
    atomic_write_json(path, manifest)
    before = snapshot(root)
    with pytest.raises(ValueError, match=field):
        sampling.check_settings(settings, name)
    with pytest.raises(ValueError, match=field):
        offline(module, root)
    assert before == snapshot(root)


@pytest.mark.parametrize("damage", ["summary", "audit", "digest", "source", "temperature", "samples",
                                    "consensus_schema", "sampling_schema"])
def test_s03_resume_still_rejects_invalid_publication_or_request(branch, monkeypatch, damage):
    module, _, opts, client, root = branch
    module.runner.run(opts, client_factory=lambda **_: client())
    args = module.resume_args()
    error = None
    if damage in ("consensus_schema", "sampling_schema"):
        _inject_retired_sampling_field(module, root, damage)
        error = damage
    elif damage in ("summary", "digest"):
        manifest = load_json(root / "manifest.json")
        if damage == "summary":
            manifest["summary"]["complete_count"] = 0
        else:
            manifest["results_sha256"].pop(f"{lifecycle.GROUP}/predictions.jsonl")
        atomic_write_json(root / "manifest.json", manifest)
    elif damage == "audit":
        path = root / lifecycle.GROUP / "voting_audit.jsonl"
        data = path.read_bytes()
        changed = data.replace(b"consensus", b"corrupted", 1)
        assert data != changed and len(data) == len(changed)
        path.write_bytes(changed)
    elif damage == "source":
        setattr(args, load_json(root / "manifest.json")["branch"] + "_run", str(root))
    else:
        setattr(args, damage, 7)
    before = snapshot(root)
    monkeypatch.setattr(module.sampling_runner, "require_credentials", lambda *_: pytest.fail("online"))
    with pytest.raises(ValueError, match=error):
        module.runner.run(args)
    assert snapshot(root) == before


@pytest.mark.parametrize("fails_again", [False, True])
def test_s04_retry_only_revotes_changed_sentence_after_all_replies(branch, calls, fails_again):
    module, _, opts, client, root = branch
    opts.limit = 2
    first = module.runner.run(opts, client_factory=lambda **_: client({1: TimeoutError()}))
    assert first["has_errors"]
    calls()
    folder = root / lifecycle.GROUP
    unchanged = read_jsonl(folder / "predictions.jsonl")[1]

    class Retry(client):
        def chat(self, messages, **kwargs):
            assert read_jsonl(folder / "statuses.jsonl")[0]["status"] == "pending"
            changed, kept = read_jsonl(folder / "predictions.jsonl")
            assert changed["prediction"] is None and kept == unchanged
            return super().chat(messages, **kwargs)

    api = Retry({1: TimeoutError()} if fails_again else {})
    result = module.runner.run(module.resume_args(), client_factory=lambda **_: api)
    assert len(api.messages) == (1 if fails_again else 2)
    assert result["has_errors"] is fails_again
    assert result["summary"]["sentences_with_errors"] == int(fails_again)
    assert calls() == ({1: 2, unchanged["idx"]: 1}, 3, 0, 2)


@pytest.mark.parametrize("name", lifecycle.OUTPUTS)
def test_s05_only_resume_repairs_missing_verified_files(branch, monkeypatch, calls, name):
    module, _, opts, client, root = branch
    initial = module.runner.run(opts, client_factory=lambda **_: client())
    calls()
    path = root / lifecycle.GROUP / name
    original = path.read_bytes()
    path.rename(root.parent / name)
    before = snapshot(root)
    monkeypatch.setattr(module.sampling_runner, "require_credentials", lambda *_: pytest.fail("online"))
    with pytest.raises((FileNotFoundError, ValueError)):
        offline(module, root)
    assert not (root.parent / "derived").exists() and snapshot(root) == before
    calls()
    assert module.runner.run(module.resume_args()) == initial
    assert path.read_bytes() == original
    assert calls() == ({1: 1}, 1, 0, 1)
    after = snapshot(root)
    for other in set(lifecycle.OUTPUTS) - {name}:
        relative = str((path.parent / other).relative_to(root))
        assert after[relative] == before[relative]


def test_s06_offline_reuses_verified_votes_and_rebinds_checkpoints(branch, calls, monkeypatch):
    module, _, _, _, root = branch
    result = case_run(branch, monkeypatch, {
        55: CASES[55].answers, 902: CASES[902].answers, 903: [None]*5, 904: [None]*5, 905: [[]]*5,
    }, unavailable={904})
    calls()
    before = snapshot(root)
    monkeypatch.setattr(module.sampling_runner, "require_credentials", lambda *_: pytest.fail("online"))
    derived = offline(module, root)
    assert calls() == ({55: 1, 902: 1, 903: 1, 904: 1, 905: 1}, 5, 1, 1)
    assert derived["has_errors"] and derived["summary"] == result["summary"]
    assert derived["summary"]["uncovered_indexes"] == [904]
    assert derived["summary"]["empty_predictions"] == {"consensus": 1, "baseline": 1, "answer_vote": 1}
    target = root.parent / "derived"
    old, new = (load_json(p / "manifest.json") for p in (root, target))
    assert new["config_sha256"] != old["config_sha256"] and new["round"] == old["round"]
    assert new["results_sha256"] == old["results_sha256"]
    records = load_json(target / "input_snapshot.json")["records"]
    states = lifecycle.load_checkpoints(target, records, new)
    lifecycle.verify_round(new, states, finished=True)
    assert before == snapshot(root)


def test_s07_published_run_with_uncompacted_updates_is_not_a_noop(branch, monkeypatch, calls):
    module, _, opts, client, root = branch
    initial = module.runner.run(opts, client_factory=lambda **_: client())
    calls()
    updates = root / lifecycle.UPDATES
    rows = read_jsonl(root / lifecycle.GROUP / "checkpoints.jsonl")
    atomic_write_jsonl(updates, rows[-1:])
    monkeypatch.setattr(module.sampling_runner, "require_credentials", lambda *_: pytest.fail("online"))
    assert module.runner.run(module.resume_args()) == initial
    assert not updates.exists()
    assert read_jsonl(root / lifecycle.GROUP / "checkpoints.jsonl") == rows
    assert calls() == ({1: 1}, 1, 0, 1)


@pytest.mark.parametrize("last_durable", [False, True])
def test_s07_offline_recovery_requires_last_committed_sample(branch, calls, monkeypatch, last_durable):
    module, _, opts, client, root = branch
    append = checkpoint_log.append_jsonl

    def stop(path, row):
        if row["sample_id"] != opts.samples or last_durable:
            append(path, row)
        if row["sample_id"] == opts.samples:
            raise OSError("interrupted commit")

    monkeypatch.setattr(checkpoint_log, "append_jsonl", stop)
    with pytest.raises(OSError, match="interrupted commit"):
        module.runner.run(opts, client_factory=lambda **_: client())
    before = snapshot(root)
    assert load_json(root / "manifest.json")["status"] == "running"
    calls()
    monkeypatch.setattr(module.sampling_runner, "require_credentials", lambda *_: pytest.fail("online"))
    if last_durable:
        assert offline(module, root)["summary"]["final_sources"] == {"consensus": 1}
        assert calls() == ({1: 1}, 1, 0, 1)
    else:
        with pytest.raises(ValueError, match="attempted"):
            offline(module, root)
        assert not (root.parent / "derived").exists()
    assert before == snapshot(root)


def test_s08_one_expected_and_one_readback_digest_per_final_file(branch, monkeypatch):
    module, _, opts, client, root = branch
    digests = Counter()

    def count(value):
        digest = sha256_json(value)
        digests[digest] += 1
        return digest

    for owner in (run_contract, lifecycle, sampling):
        monkeypatch.setattr(owner, "sha256_json", count)
    module.runner.run(opts, client_factory=lambda **_: client())
    # Only count the three terminal projections, excluding baseline and pending rows.
    for name in lifecycle.OUTPUTS:
        rows = read_jsonl(root / lifecycle.GROUP / name)
        assert digests[sha256_json(rows)] == 2


@pytest.mark.parametrize("mutation", ["swap", "votes"])
def test_s08_digests_bind_the_checked_rows_before_dispatch(branch, monkeypatch, mutation):
    module, _, opts, client, root = branch
    write = lifecycle.write_outputs

    def misdirect(path, files):
        predictions, statuses, audits = (f"{lifecycle.GROUP}/{name}" for name in lifecycle.OUTPUTS)
        if files[statuses][0]["status"] == "complete":
            if mutation == "swap":
                files[predictions], files[statuses] = files[statuses], files[predictions]
            else:
                files[audits][0]["valid_votes"] += 1
        write(path, files)

    monkeypatch.setattr(lifecycle, "write_outputs", misdirect)
    with pytest.raises(ValueError, match="Published result differs"):
        module.runner.run(opts, client_factory=lambda **_: client())
    assert load_json(root / "manifest.json")["status"] == "running"


@pytest.mark.parametrize("name", lifecycle.OUTPUTS)
@pytest.mark.parametrize("fault", ["duplicate", "drop", "column", "order", "replace", "write"])
def test_s08_bad_final_write_never_completes_and_can_resume(branch, monkeypatch, name, fault):
    module, _, opts, client, root = branch
    opts.limit = 2
    write = io_utils._atomic_write
    target = root / lifecycle.GROUP / name

    def corrupt(path, data):
        if path != target:
            return write(path, data)
        rows = [json.loads(line) for line in data.splitlines()]
        if any(row.get("status", row.get("final_status")) == "pending" or
               ("prediction" in row and row["prediction"] is None) for row in rows):
            return write(path, data)
        if fault == "write":
            raise OSError("interrupted output")
        if fault == "duplicate":
            rows.append(rows[0])
        elif fault == "drop":
            rows.pop()
        elif fault == "column":
            rows = [dict(idx=row["idx"], bad_column=True) for row in rows]
        elif fault == "order":
            rows.reverse()
        else:
            rows[0]["idx"] = 100
        write(path, io_utils._jsonl_text(rows))

    with monkeypatch.context() as patch:
        patch.setattr(io_utils, "_atomic_write", corrupt)
        with pytest.raises(OSError if fault == "write" else ValueError):
            module.runner.run(opts, client_factory=lambda **_: client())
    assert load_json(root / "manifest.json")["status"] == "running"
    monkeypatch.setattr(module.sampling_runner, "require_credentials", lambda *_: pytest.fail("online"))
    assert not module.runner.run(module.resume_args())["has_errors"]
    assert read_jsonl(target)[0]["idx"] == 1
