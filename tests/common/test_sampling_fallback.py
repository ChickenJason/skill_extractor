"""Business-level fallback and coverage checks shared by both sampling branches."""

from pathlib import Path
import shutil
import subprocess

import pytest

from common import sampling, sampling_lifecycle as lifecycle
from common.io_utils import atomic_write_json, atomic_write_jsonl, load_json, read_jsonl, sha256_json
from common.qwen_client import QwenRequestError
from common.run_contract import inference_inputs
from tests.common.consensus_cases import CASES, SENTENCE, prediction
from tests.run_fixtures import publish_results
from tests.test_trf_interaction import fixture
from tests import test_helpfulness_sampling as hs, test_trf_sampling as ts
from tests.test_trf_consensus_voting import CONFIG, projection, samples, file_hashes


@pytest.mark.parametrize("values,first,votes,step", [
    ([None, [], None, None, []], 2, 2, "votes"),
    ([None, [(0, 1)], [], None], 2, 1, "sample_id"),
    ([None, None, [], None], 3, 1, "single_valid"),
    ([[(0, 1)], [(0, 1)], [(2, 3)], [(2, 3)], [(2, 3), (4, 5)], [], []], 3, 2, "jaccard"),
])
def test_t11_vote_audit_tracks_original_positions(values, first, votes, step):
    rows = samples(*(prediction(v) if v is not None else None for v in values))
    record, status, audit = projection(rows, len(rows), sentence=SENTENCE, baseline=prediction([]))
    assert record["prediction"] == rows[first-1]["prediction"]
    assert status["has_errors"] is (None in values)
    assert audit["final_source"] == "answer_vote" and audit["fallback_used"]
    assert (audit["winner_sample_id"], audit["answer_votes"], audit["tie_break"]) == (first, votes, step)


def test_t22_whole_answer_can_lose_an_exact_lock():
    rows = samples(*(prediction(v) for v in CASES[902].answers))
    result, status, audit = projection(rows, 5, sentence=SENTENCE)
    assert result["prediction"] == prediction([]) and not status["has_errors"]
    assert audit["consensus_status"] == "unsolved" and audit["existence_outcome"] == "positive"
    assert audit["positive_to_negative"] and audit["lost_locked_span_count"] == audit["locked_span_count"] == 1
    assert audit["accepted_span_details"] == [] and audit["valid_votes"] == 5
    assert (audit["final_source"], audit["winner_sample_id"], audit["answer_votes"]) == ("answer_vote", 4, 2)


def test_t16_t29_summary_rejects_missing_and_contradictory_projections():
    records = [dict(idx=i, sentence=SENTENCE, baseline_status="pending",
                    baseline_prediction=None) for i in range(3)]
    states = {i: samples(*([value]*3), idx=i) for i, value in enumerate(
        [prediction([(0, 1)]), prediction([]), None])}
    manifest = {"settings": {"samples": 3, "aggregation": CONFIG, "selected_count": 3,
                             "selected_indexes_sha256": sha256_json([0, 1, 2])},
                "config_sha256": "a"*64, "round": {"id": 1, "targets": [[i, j] for i in states for j in (1,2,3)]}}
    manifest["round_sha256"] = sha256_json([manifest["config_sha256"], manifest["round"]])
    outputs = {i: lifecycle.project(records[i], values, manifest) for i, values in states.items()}
    summary = lifecycle.summary(outputs, states, manifest, records)
    assert summary["prediction_coverage"] == 2/3 and summary["uncovered_indexes"] == [2]
    assert summary["empty_predictions"] == {"consensus": 1}
    assert summary["consensus_statuses"] == {"accepted": 1, "negative": 1, "abstained": 1}
    assert summary == lifecycle.summary(outputs, states, manifest, records)
    with pytest.raises(ValueError):
        lifecycle.summary({0: outputs[0], 1: outputs[1]}, states, manifest, records)
    for idx, column, field, value in ((2, 0, "prediction", prediction([])), (1, 0, "prediction", None),
                                      (0, 2, "final_source", None), (2, 2, "idx", 0), (0, 0, "sentence", "x"),
                                      (0, 2, "valid_votes", 3.0), (0, 2, "invalid_votes", False),
                                      (1, 2, "has_skill_votes", False), (1, 1, "has_errors", 0),
                                      (2, 2, "consensus_status", "negative"), (2, 2, "fallback_used", 0),
                                      (2, 2, "no_prediction_reason", None), (0, 2, "baseline_eligible", 0)):
        row = outputs[idx][column]
        old, row[field] = row[field], value
        with pytest.raises(ValueError):
            lifecycle.summary(outputs, states, manifest, records)
        row[field] = old


@pytest.fixture(params=[ts, hs], ids=["trf", "helpfulness"])
def branch(request, fixture, monkeypatch):
    project, roots = fixture
    module = request.param
    if module is hs:
        source = roots["helpfulness"]
        hs.save_source(source)
        monkeypatch.setattr(hs.runner, "PROJECT_ROOT", project)
        opts, client = hs.args(source, "--samples", "3"), hs.FakeClient
    else:
        source = roots["trf"]
        opts, client = ts.args(roots, "--samples", "3"), ts.SamplingClient
    monkeypatch.setattr(module.sampling_runner, "require_credentials", lambda *_: ("fake", "offline"))
    root = project / "output" / module.runner.__package__ / opts.run_id
    return module, source, opts, client, root


def pending_baseline(root):
    for name in ("predictions", "statuses"):
        path = root / (name + ".jsonl")
        rows = read_jsonl(path)
        row = next(r for r in rows if r["idx"] == 1)
        if name == "predictions":
            row["prediction"] = None
        else:
            row.update(status="pending", error=None)
        atomic_write_jsonl(path, rows)
    publish_results(root)


@pytest.mark.parametrize("file", ["prompts/records.json", "predictions.jsonl", "statuses.jsonl"])
@pytest.mark.parametrize("damage", ["missing", "duplicate", "wrong"])
def test_t16_scope_verified_before_limit(branch, monkeypatch, file, damage):
    module, source, opts, _, root = branch
    path = source / file
    prompts = file.endswith(".json")
    rows = (load_json if prompts else read_jsonl)(path)
    i = next(j for j, row in enumerate(rows) if row["idx"] > 1)
    if damage == "missing":
        rows.pop(i)
    elif damage == "duplicate":
        rows.append(rows[i])
    elif prompts or file.startswith("predictions"):
        rows[i]["sentence"] = "different sentence"
    else:
        rows[i]["idx"] = 999
    (atomic_write_json if prompts else atomic_write_jsonl)(path, rows)
    if prompts:
        manifest = load_json(source / "manifest.json")
        manifest.update(input_sha256=sha256_json(inference_inputs(rows)))
        atomic_write_json(source / "manifest.json", manifest)
    publish_results(source)
    before = file_hashes(source)
    monkeypatch.setattr(module.sampling_runner, "require_credentials", lambda *_: pytest.fail("premature call"))
    with pytest.raises(ValueError):
        module.runner.run(opts)
    assert file_hashes(source) == before and not root.exists()


@pytest.mark.parametrize("damage", ["factory", "wrapped", "conversation", "parser", "commit"])
def test_t15_internal_errors_stop_before_persisting_a_bad_sample(branch, monkeypatch, damage):
    module, _, opts, client, root = branch
    def fail(*args, **kwargs):
        raise AssertionError("internal failure")
    factory = lambda **_: client()
    if damage == "factory":
        factory = fail
    elif damage == "wrapped":
        factory = lambda **_: client({1: QwenRequestError("unknown", attempts=1, retriable=False)})
    elif damage == "conversation":
        factory = lambda **_: client({2: RuntimeError("bad calculation")})
    elif damage == "parser":
        from trf_inference import AskQwen_trf
        from helpfulness_inference import AskQwen_helpfulness
        def broken(content, sentence):
            raise TypeError("unexpected parser bug")
        monkeypatch.setattr(AskQwen_trf if module is ts else AskQwen_helpfulness,
                            "parse_response_with_reconstruction", broken)
    else:
        monkeypatch.setattr(module.sampling_runner, "run_conversation", lambda *_a, **_k:
                            dict(status="complete", prediction={"has_skill": True, "spans": []}, error=None))
    with pytest.raises({"factory": AssertionError, "wrapped": QwenRequestError, "conversation": RuntimeError,
                        "parser": TypeError, "commit": ValueError}[damage]):
        module.runner.run(opts, client_factory=factory)
    assert load_json(root/"manifest.json")["status"] == "running"
    assert not (root/"checkpoint_updates.jsonl").exists() and not (root/"failed_responses.jsonl").exists()
    assert all(r["status"] == "pending" for r in read_jsonl(root/lifecycle.GROUP/"checkpoints.jsonl"))


def test_t29_retries_replace_coverage_and_failure_counts(branch):
    module, source, opts, client, root = branch
    pending_baseline(source)
    for i, (failed, calls, origin) in enumerate(((3, 3, None), (2, 4, "answer_vote"), (0, 4, "consensus"))):
        api = client({k+1: TimeoutError("timeout") for k in range(failed)})
        result = module.runner.run(opts if i == 0 else module.resume_args(), client_factory=lambda **_: api)
        audit, = read_jsonl(root/lifecycle.GROUP/"voting_audit.jsonl")
        summary = result["summary"]
        assert len(api.messages) == calls and result["has_errors"] is bool(failed)
        assert audit["final_source"] == origin and audit["invalid_votes"] == failed
        assert summary["uncovered_indexes"] == ([1] if origin is None else [])
        assert summary["prediction_coverage"] == float(i > 0)
        assert summary["final_sources"] == ({origin: 1} if origin else {})
        assert summary["failures"].get("request_error", 0) == failed
        assert summary["pending_count"] == 0 and sum(summary["consensus_statuses"].values()) == 1
        assert len(load_json(root/"manifest.json")["results_sha256"]) == 3


@pytest.mark.parametrize("case", ["retry", "locked", "changed", "complete_after_compaction"])
def test_t24_durable_round_is_required_for_offline_recovery(branch, monkeypatch, case):
    module, source, opts, client, root = branch
    pending_baseline(source)
    def stop(*args, **kwargs):
        raise RuntimeError("interruption")
    with monkeypatch.context() as patch:
        patch.setattr(lifecycle, "finish", stop)
        with pytest.raises(RuntimeError, match="interruption"):
            module.runner.run(opts, client_factory=lambda **_: client({k: TimeoutError() for k in range(1,4)}))
    if case == "retry":
        with pytest.raises(RuntimeError, match="interruption"):
            module.runner.run(module.resume_args(), client_factory=stop)
    assert load_json(root/"manifest.json")["status"] == "running"
    before = file_hashes(root)
    monkeypatch.setattr(module.sampling_runner, "require_credentials", lambda *_: pytest.fail("offline"))
    run = lambda: module.runner.run(module.runner.parse_args(["--run-id", "revote", "--reaggregate-from", str(root)]))
    target = root.parent / "revote"
    if case == "complete_after_compaction":
        result = run()
        assert result["summary"]["uncovered_indexes"] == [1]
        saved = load_json(target/"manifest.json")
        assert saved["run_id"] != root.name and saved["status"] == "completed_with_errors"
        evidence = saved["reaggregation_source"]
        assert evidence["source_status"] == "running" and evidence["recovered_interruption"]
        assert evidence["files"] == sampling.source_files(root)
    elif case == "locked":
        with sampling.source_guard(root), pytest.raises(ValueError, match="active"):
            run()
    else:
        if case == "changed":
            current = sampling.source_files(root)
            chain = iter([current, current, {**current, "manifest.json": "0"*64}])
            monkeypatch.setattr(sampling, "source_files", lambda _: next(chain))
        with pytest.raises(ValueError, match="attempted|changed"):
            run()
    if case != "complete_after_compaction":
        assert not (target/"manifest.json").exists()
    assert before == file_hashes(root)


@pytest.mark.parametrize("name", ["trf", "helpfulness"])
def test_t13_old_powershell_parameter_is_rejected(name, tmp_path):
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        pytest.skip("PowerShell unavailable")
    script = Path(__file__).resolve().parents[2] / "scripts" / (name+"_interaction") / "run.ps1"
    sentry = tmp_path / "unreachable.ps1"
    sentry.write_text("exit 0", encoding="utf-8")
    result = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-File", str(script),
                             "-RunId", "old", "-IouThreshold", "0.5", "-PythonExecutable", str(sentry)],
                            capture_output=True)
    assert result.returncode != 0 and b"IouThreshold" in result.stderr


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("conflict", [True, False])
def test_t10_three_entry_points_keep_the_same_raw_decision(branch, workers, conflict):
    from collections import deque
    import json
    from self_annotator.consensus import aggregate_sentence

    module, _, opts, client, root = branch
    sentence = "Use SQL ."
    values = ([[(0, 1), (2, 3), (4, 7)], [(0, 1), (2, 7)], [(0, 1), (2, 6)], [], []]
              if conflict else [[(0, 7)], [(4, 7)], None, [(4, 7)], [(4, 7)]])
    answers = deque(values)
    opts.workers = workers
    opts.samples = 5

    class Replies(client):
        def chat(self, messages, **kwargs):
            if len(messages) != 3:
                return super().chat(messages, **kwargs)
            intervals = answers.popleft()
            if intervals is None:
                raise TimeoutError("timeout")
            tagged = sentence
            for left, right in reversed(intervals):
                tagged = tagged[:left] + "<skill>" + tagged[left:right] + "</skill>" + tagged[right:]
            return {"content": json.dumps({"annotated_sentence": tagged})}

    result = module.runner.run(opts, client_factory=lambda **_: Replies())
    audit, = read_jsonl(root/lifecycle.GROUP/"voting_audit.jsonl")
    checked = read_jsonl(root/lifecycle.GROUP/"checkpoints.jsonl")
    assert not answers and [r["sample_id"] for r in checked] == list(range(1, 6))
    parsed = [dict(sample_index=i, request_status="ok" if v is not None else "failed",
                   parse_status="ok" if v is not None else "failed",
                   annotation={**prediction(v, sentence), "has_skill": int(bool(v))} if v is not None else None)
              for i, v in enumerate(values)]
    for detailed in [True, False]:
        decision, _, _ = aggregate_sentence(1, sentence, parsed[::-1], CONFIG, include_audit=detailed)
        assert decision["status"] == audit["consensus_status"]
        assert decision["reasons"] == audit["reasons"]
        assert decision["accepted_span_details"] == audit["accepted_span_details"]
        for key, value in decision["existence_consensus"].items():
            assert audit["existence_outcome" if key == "outcome" else key] == value
    assert result["has_errors"] is (not conflict)
    if conflict:
        assert result["summary"]["positive_to_negative"] == result["summary"]["lost_locked_spans"] == 1
        assert result["summary"]["empty_predictions"] == {"answer_vote": 1}


@pytest.mark.parametrize("value,origin", [(ts.EMPTY, "baseline"), (ts.POSITIVE, "baseline"), (None, None)])
def test_t11_t29_all_failures_keep_the_baseline_and_coverage_distinct(branch, value, origin):
    module, source, opts, client, root = branch
    if value is None:
        pending_baseline(source)
    else:
        path = source/"predictions.jsonl"
        rows = read_jsonl(path)
        next(row for row in rows if row["idx"] == 1)["prediction"] = value
        atomic_write_jsonl(path, rows)
        publish_results(source)
    api = client({k: TimeoutError("timeout") for k in (1, 2, 3)})
    result = module.runner.run(opts, client_factory=lambda **_: api)
    assert result["has_errors"] and result["status"] == "completed_with_errors"
    assert result["summary"]["empty_predictions"] == ({"baseline": 1} if value == ts.EMPTY else {})
    assert result["summary"]["prediction_coverage"] == float(value is not None)
    audit, = read_jsonl(root/lifecycle.GROUP/"voting_audit.jsonl")
    assert audit["final_source"] == origin and audit["fallback_used"] is (origin is not None)
    assert audit["valid_votes"] == 0 and audit["consensus_status"] == "abstained"
    assert all(audit[k] is None for k in ("winner_sample_id", "tie_break", "answer_votes"))
    row, = read_jsonl(root/lifecycle.GROUP/"predictions.jsonl")
    assert row["prediction"] == value
