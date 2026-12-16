"""Half-support consensus, current checkpoints and offline aggregation."""

from hashlib import sha256
import json
from pathlib import Path
import random
import shutil
import subprocess

import pytest

from tests.test_trf_sampling import (
    sampling_fixture, args, resume_args, SamplingClient, POSITIVE, EMPTY, output,
)
from self_annotator.config import load_config
from tests.test_trf_interaction import fixture, load_json, read_jsonl, mutate_json
from common.qwen_client import QwenRequestError
from self_annotator.consensus import aggregate_sentence, aggregate_predictions
from trf_interaction import runner, sampling_runner
from trf_interaction.voting import (
    VOTING_VERSION, vote_samples, voting_configuration,
)


def prediction(sentence, *texts):
    spans = [{"start": sentence.index(t), "end": sentence.index(t) + len(t), "text": t} for t in texts]
    return {"has_skill": bool(spans), "spans": sorted(spans, key=lambda s: s["start"])}


def samples(*predictions):
    return [{"sample_id": i, "status": "complete" if p is not None else "request_error", "prediction": p}
            for i, p in enumerate(predictions, 1)]


def test_consensus_can_combine_spans_without_any_exact_answer_vote():
    sentence = "SQL Python Excel"
    rows = samples(prediction(sentence, "SQL", "Python"), prediction(sentence, "SQL", "Excel"),
                   prediction(sentence, "Python", "Excel"), prediction(sentence, "SQL", "Python"),
                   prediction(sentence, "Excel"))
    assert vote_samples(rows, 5, sentence=sentence) == prediction(sentence, "SQL", "Python", "Excel")


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 20])
def test_thresholds_support_any_positive_sample_count(n):
    config = voting_configuration(n)
    for key in ("min_valid_samples", "min_has_skill_votes", "min_exact_candidate_votes",
                "min_exact_accept_votes", "min_family_candidate_votes", "hard_match_family_votes"):
        assert config["aggregation"][key] == (n + 1) // 2
    assert config["aggregation"]["min_no_skill_votes"] == (4 * n + 4) // 5
    assert config["aggregation"]["hard_match"] == {
        "overlap_metric": "character_iou", "iou_threshold": 0.5, "comparison_epsilon": 1e-12}
    assert load_config(Path(__file__).resolve().parents[1] / "config/self_annotator_qwen.json")[
        "aggregation"]["hard_match"]["overlap_metric"] == "anchor_character_coverage"
    answer = prediction("SQL", "SQL")
    assert vote_samples(samples(*([answer] * n)), n, sentence="SQL", configuration=config) == answer


def consensus_for(sentence, values):
    return aggregate_predictions(17, sentence, [(i, p) for i, p in enumerate(values) if p is not None],
                                 voting_configuration(len(values))["aggregation"], total_samples=len(values))


@pytest.mark.parametrize("n", [2, 4, 6])
def test_half_of_samples_can_accept_disjoint_spans(n):
    sentence = "SQL Python"
    a, b = prediction(sentence, "SQL"), prediction(sentence, "Python")
    values = [a] * (n // 2) + [b] * (n // 2)
    assert consensus_for(sentence, values)["status"] == "accepted"
    assert vote_samples(samples(*values), n, sentence=sentence) == prediction(sentence, "SQL", "Python")


@pytest.mark.parametrize("n", [2, 4, 6])
def test_half_valid_samples_can_form_consensus_without_shrinking_n(n):
    values = [POSITIVE] * (n // 2) + [None] * (n // 2)
    assert consensus_for("Use SQL .", values)["status"] == "accepted"
    assert vote_samples(samples(*values), n, sentence="Use SQL .") == POSITIVE
    below = [POSITIVE] * (n // 2 - 1) + [None] * (n // 2 + 1)
    assert consensus_for("Use SQL .", below)["status"] == "abstained"


@pytest.mark.parametrize("n", [4, 6, 8])
def test_half_supported_family_can_resolve_without_an_exact_half_span(n):
    sentence = "project planning"
    narrow, wide = prediction(sentence, "planning"), prediction(sentence, sentence)
    values = [narrow] * (n // 2 - 1) + [wide] + [None] * (n // 2)
    assert consensus_for(sentence, values)["status"] == "accepted"
    assert vote_samples(samples(*values), n, sentence=sentence) == narrow


@pytest.mark.parametrize("n", [2, 4, 6, 8])
def test_half_supported_overlapping_spans_keep_conflict_fallback(n):
    sentence = "project planning"
    wide, narrow = prediction(sentence, sentence), prediction(sentence, "planning")
    for first, second in ((wide, narrow), (narrow, wide)):
        values = [first] * (n // 2) + [second] * (n // 2)
        assert consensus_for(sentence, values)["status"] == "unsolved"
        # Both exact boundaries pass, then conflict; whole-answer Jaccard also ties.
        assert vote_samples(samples(*values), n, sentence=sentence) == first


@pytest.mark.parametrize("n", [3, 5, 7])
def test_odd_sample_boundary_ties_use_symmetric_iou_then_earliest_sample(n):
    sentence = "project planning"
    wide, narrow = prediction(sentence, sentence), prediction(sentence, "planning")
    for first, second in ((wide, narrow), (narrow, wide)):
        values = [first] * (n // 2) + [second] * (n // 2) + [EMPTY]
        assert vote_samples(samples(*values), n, sentence=sentence) == first


def test_exact_majority_cannot_be_overridden_by_broader_boundaries():
    sentence = "project planning"
    narrow, wide = prediction(sentence, "planning"), prediction(sentence, sentence)
    assert vote_samples(samples(narrow, narrow, narrow, wide, wide), 5, sentence=sentence) == narrow


def test_unresolved_family_falls_back_to_a_complete_observed_answer():
    sentence = "alpha beta gamma delta"
    modal = prediction(sentence, "alpha beta")
    assert vote_samples(samples(modal, modal, prediction(sentence, "beta gamma"),
                                prediction(sentence, "gamma delta"), EMPTY), 5, sentence=sentence) == modal


def test_six_samples_accept_python_directly_at_three_votes(monkeypatch):
    from trf_interaction import voting
    sentence = "SQL Python Excel"
    a, b, c = prediction(sentence, "SQL"), prediction(sentence, "Python"), prediction(sentence, "Python", "Excel")
    monkeypatch.setattr(voting, "_winner", lambda *a: pytest.fail("Consensus should succeed"))
    assert vote_samples(samples(a, a, b, b, c, EMPTY), 6, sentence=sentence) == b


def test_complete_answer_tie_still_uses_sample_jaccard_before_sample_order():
    sentence = "SQL Python Excel"
    a, b, c = prediction(sentence, "SQL"), prediction(sentence, "Python"), prediction(sentence, "Python", "Excel")
    values = [a, a, b, b, c, EMPTY, EMPTY]
    assert consensus_for(sentence, values)["status"] == "unsolved"
    assert vote_samples(samples(*values), 7, sentence=sentence) == b


def test_half_positive_votes_pass_while_negative_threshold_stays_at_eighty_percent():
    assert vote_samples(samples(EMPTY, POSITIVE, POSITIVE, EMPTY), 4, sentence="Use SQL .") == POSITIVE
    assert vote_samples(samples(EMPTY, EMPTY, EMPTY, EMPTY, POSITIVE), 5, sentence="Use SQL .") == EMPTY


def test_insufficient_valid_samples_still_uses_an_observed_answer():
    assert vote_samples(samples(None, None, POSITIVE, None, None), 5,
                        sentence="Use SQL .", baseline=EMPTY) == POSITIVE


@pytest.mark.parametrize("rows", [samples(POSITIVE), samples(POSITIVE) + [{"status": "pending"}]])
def test_unfinished_samples_do_not_publish_a_final_or_baseline_answer(rows):
    assert vote_samples(rows, 2, sentence="Use SQL .", baseline=POSITIVE) is None


@pytest.mark.parametrize("baseline", [POSITIVE, EMPTY])
def test_all_failed_uses_a_valid_baseline(baseline):
    assert vote_samples(samples(None, None), 2, sentence="Use SQL .", baseline=baseline) == baseline


@pytest.mark.parametrize("baseline", [None, {"has_skill": True, "spans": []},
                                       {"has_skill": True, "spans": [{"start": 0, "end": 3, "text": "SQL"}]}])
def test_missing_or_invalid_baseline_is_a_technical_failure(baseline):
    assert vote_samples(samples(None), 1, sentence="Use SQL .", baseline=baseline) is None


def test_conflicting_consensus_uses_complete_answer_fallback(monkeypatch):
    from trf_interaction import voting
    monkeypatch.setattr(voting, "aggregate_predictions", lambda *a, **kw: {
        "status": "unsolved", "accepted_span_details": []})
    assert vote_samples(samples(POSITIVE, POSITIVE, EMPTY), 3, sentence="Use SQL .") == POSITIVE


def test_prediction_only_consensus_matches_full_self_annotator_path():
    rng = random.Random(20261128)
    sentence = "alpha beta gamma delta"
    candidates = [EMPTY, prediction(sentence, "alpha"), prediction(sentence, "alpha beta"),
                  prediction(sentence, "beta"), prediction(sentence, "beta gamma"),
                  prediction(sentence, "gamma delta"), prediction(sentence, "delta"),
                  prediction(sentence, "alpha", "gamma"), prediction(sentence, "beta", "delta")]
    for _ in range(500):
        count = rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 15])
        values = [rng.choice(candidates + [None]) for _ in range(count)]
        adapted = [{"sample_index": i, "parse_status": "ok" if p is not None else "failed",
                    "annotation": {"has_skill": int(p["has_skill"]), "spans": p["spans"]} if p is not None else None,
                    "parse_error": "unavailable_sample"} for i, p in enumerate(values)]
        config = voting_configuration(count)["aggregation"]
        full, _, _ = aggregate_sentence(17, sentence, adapted, config, total_samples=count)
        lean = aggregate_predictions(17, sentence, [(i,p) for i,p in enumerate(values) if p is not None],
                                     config, total_samples=count)
        assert lean["status"] == full["status"]
        for result in (lean, full):
            result["accepted_span_details"] = [{k: s[k] for k in ("start", "end", "text")}
                                                for s in result["accepted_span_details"]]
        assert lean["accepted_span_details"] == full["accepted_span_details"]
        if full["status"] in ("accepted", "negative"):
            expected = {"has_skill": bool(full["accepted_span_details"]), "spans": [
                {k: span[k] for k in ("start", "end", "text")} for span in full["accepted_span_details"]]}
            assert vote_samples(samples(*values), count, sentence=sentence, idx=17) == expected


def file_hashes(root):
    return {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("entry", ["resume", "reaggregate"])
@pytest.mark.parametrize("old", ["schema1", "sampling-v1", "skill-trf-answer-plurality-v1", "skill-trf-span-consensus-fallback-v2",
                                  "skill-trf-half-consensus-fallback-v3"])
def test_old_runs_are_rejected_without_modifying_files(sampling_fixture, monkeypatch, entry, old):
    workspace, roots = sampling_fixture
    result = runner.run(args(roots, "--samples", "1"), client_factory=lambda **_: SamplingClient())
    root = Path(result["run_root"])
    if old == "schema1":
        mutate_json(root / "manifest.json", lambda x: x.update(schema_version=1))
    elif old == "sampling-v1":
        mutate_json(root / "manifest.json", lambda x: x.update(sampling_version="skill-trf-multi-sample-v1"))
    else:
        def old_manifest(value):
            value["voting_version"] = old
            if old.endswith("v1"):
                value["settings"].pop("voting")
            else:
                value["settings"]["voting"]["version"] = old
        mutate_json(root / "manifest.json", old_manifest)
    before = file_hashes(root)
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Reject before calls"))
    command = resume_args() if entry == "resume" else runner.parse_args([
        "--run-id", "revoted", "--reaggregate-from", str(root)])
    with pytest.raises(ValueError, match="Incompatible|Unsupported voting version"):
        runner.run(command)
    assert file_hashes(root) == before
    assert not (workspace / "output/trf_interaction/revoted").exists()


@pytest.mark.parametrize("entry", ["resume", "reaggregate"])
def test_missing_checkpoints_never_falls_back_to_attempt_log(sampling_fixture, monkeypatch, entry):
    workspace, roots = sampling_fixture
    result = runner.run(args(roots, "--samples", "1"), client_factory=lambda **_: SamplingClient())
    root = Path(result["run_root"])
    path = output(result) / "checkpoints.jsonl"
    path.rename(path.with_name("attempts.jsonl"))
    before = file_hashes(root)
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Reject before calls"))
    command = resume_args() if entry == "resume" else runner.parse_args([
        "--run-id", "revoted", "--reaggregate-from", str(root)])
    with pytest.raises(ValueError, match="Missing sampling checkpoints"):
        runner.run(command)
    assert file_hashes(root) == before
    assert not (workspace / "output/trf_interaction/revoted").exists()


def test_offline_reaggregation_of_current_run_preserves_source(sampling_fixture, monkeypatch):
    _, roots = sampling_fixture
    wide, narrow = '<skill>Use SQL</skill> .', 'Use <skill>SQL</skill> .'
    client = SamplingClient({3 * i: json.dumps({"annotated_sentence": text})
                             for i, text in enumerate([wide, wide, narrow, narrow], 1)})
    result = runner.run(args(roots, "--samples", "4"), client_factory=lambda **_: client)
    source = Path(result["run_root"])
    expected = read_jsonl(output(result) / "predictions.jsonl")
    assert expected[0]["prediction"]["spans"][0]["text"] == "Use SQL"
    before = file_hashes(source)
    (roots["trf"] / "manifest.json").unlink()
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Offline"))
    result = runner.run(runner.parse_args(["--run-id", "revoted", "--reaggregate-from", str(source)]))
    target = Path(result["run_root"])
    assert read_jsonl(output(result) / "predictions.jsonl") == expected
    assert file_hashes(source) == before
    assert not (output(result) / "attempts.jsonl").exists()
    saved = load_json(target / "manifest.json")
    assert saved["voting_version"] == VOTING_VERSION and saved["offline_reaggregation"]
    with pytest.raises(ValueError, match="Offline reaggregation"):
        runner.run(runner.parse_args(["--run-id", "revoted", "--resume"]))
    with pytest.raises(FileExistsError):
        runner.run(runner.parse_args(["--run-id", "sampling", "--reaggregate-from", str(source)]))


def test_offline_reaggregation_of_failed_run_uses_baseline(sampling_fixture, monkeypatch):
    _, roots = sampling_fixture
    result = runner.run(args(roots, "--samples", "1"), client_factory=lambda **_: SamplingClient({
        1: QwenRequestError("failed", attempts=1, retriable=True)}))
    source = Path(result["run_root"])
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Offline"))
    result = runner.run(runner.parse_args(["--run-id", "revoted", "--reaggregate-from", str(source)]))
    assert read_jsonl(output(result) / "predictions.jsonl")[0]["prediction"] == POSITIVE
    assert result["has_errors"]


@pytest.mark.parametrize("damage", ["configuration", "version", "nested_version", "extra_field"])
def test_frozen_voting_configuration_is_validated_before_resume(sampling_fixture, monkeypatch, damage):
    _, roots = sampling_fixture
    result = runner.run(args(roots, "--samples", "1"), client_factory=lambda **_: SamplingClient())
    root = Path(result["run_root"])
    if damage == "configuration":
        mutate_json(root / "manifest.json", lambda x: x["settings"]["voting"]["aggregation"].update(min_valid_samples=99))
    elif damage == "version":
        mutate_json(root / "manifest.json", lambda x: x.update(voting_version="unknown"))
    elif damage == "nested_version":
        mutate_json(root / "manifest.json", lambda x: x["settings"]["voting"].update(version="unknown"))
    else:
        mutate_json(root / "manifest.json", lambda x: x["settings"]["voting"].update(old_metadata=True))
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Reject before calling"))
    before = file_hashes(root)
    with pytest.raises(ValueError):
        runner.run(resume_args())
    assert file_hashes(root) == before


@pytest.mark.parametrize("case", ["pending", "corrupt"])
def test_invalid_reaggregation_source_does_not_create_output(sampling_fixture, case):
    workspace, roots = sampling_fixture
    result = runner.run(args(roots, "--samples", "1"), preview=True)
    source = Path(result["preview_root"])
    if case == "corrupt":
        (output(result) / "checkpoints.jsonl").write_text('{"idx":', encoding="utf-8")
    with pytest.raises(ValueError):
        runner.run(runner.parse_args(["--run-id", "revoted", "--reaggregate-from", str(source)]))
    assert not (workspace / "output/trf_interaction/revoted").exists()


@pytest.mark.parametrize("extra", [("--resume",), ("--samples", "4"), ("--variant", "all"),
                                   ("--temperature", "0"), ("--trf-run", "ignored"), ("--iou-threshold", "0.6")])
def test_reaggregation_rejects_sampling_overrides(extra):
    with pytest.raises(SystemExit):
        runner.parse_args(["--run-id", "revoted", "--reaggregate-from", "source", *extra])


def test_powershell_forwards_reaggregation_without_trf_source(tmp_path):
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        pytest.skip("PowerShell is unavailable")
    output, capture = tmp_path / "captured.json", tmp_path / "capture.ps1"
    capture.write_text("$args | ConvertTo-Json -Compress | Set-Content -LiteralPath '"
                       + str(output).replace("'", "''") + "'\n$global:LASTEXITCODE = 0\n", encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts/trf_interaction/run.ps1"
    result = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-File", str(script), "-RunId", "revoted",
                             "-ReaggregateFrom", "output/trf_interaction/source", "-PythonExecutable", str(capture)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    parsed = runner.parse_args(json.loads(output.read_text(encoding="utf-8-sig"))[1:])
    assert parsed.reaggregate_from == "output/trf_interaction/source" and parsed.trf_run is None
