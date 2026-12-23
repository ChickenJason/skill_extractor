"""Shared self-annotation consensus, current checkpoints and offline aggregation."""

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
    defaults = load_config(Path(__file__).resolve().parents[1] / "config/self_annotator_qwen.json")
    assert config["aggregation"] == defaults["aggregation"]
    assert config["aggregation"]["min_valid_samples"] == 3
    assert config["aggregation"]["hard_match"] == {
        "overlap_metric": "character_iou", "selection_rule": "overlap_votes", "iou_threshold": 0.4,
    }
    assert voting_configuration(n, 0.9)["aggregation"]["hard_match"]["iou_threshold"] == 0.9
    assert config == voting_configuration(n)
    answer = prediction("SQL", "SQL")
    assert vote_samples(samples(*([answer] * n)), n, sentence="SQL", configuration=config) == answer


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 20])
def test_thresholds_depend_only_on_valid_answers_and_do_not_mutate_run_settings(n):
    config = voting_configuration(n)
    for valid in range(n + 1):
        records = [
            {"sample_index": i, "parse_status": "failed"} if i < n - valid else
            {"sample_index": i, "parse_status": "ok", "annotation": {"has_skill": 0, "spans": []}}
            for i in range(n)
        ]
        decision, audit, _ = aggregate_sentence(1, "Use SQL .", records, config["aggregation"], total_samples=n)
        assert decision["status"] == ("negative" if valid >= 3 else "abstained")
        assert decision["existence_consensus"]["valid_votes"] == valid
        required = 3 * valid / 5
        assert audit["vote_thresholds"] == {
            "min_has_skill_votes": required, "min_no_skill_votes": 4 * valid / 5,
            "min_exact_candidate_votes": required, "min_exact_accept_votes": required,
            "min_family_candidate_votes": required, "hard_match_family_votes": required,
        }
    assert config == voting_configuration(n)


def consensus_for(sentence, values):
    return aggregate_predictions(17, sentence, [(i, p) for i, p in enumerate(values) if p is not None],
                                 voting_configuration(len(values))["aggregation"], total_samples=len(values))


@pytest.mark.parametrize("n", [2, 4, 6])
def test_half_of_samples_cannot_accept_disjoint_spans(n):
    sentence = "SQL Python"
    a, b = prediction(sentence, "SQL"), prediction(sentence, "Python")
    values = [a] * (n // 2) + [b] * (n // 2)
    assert consensus_for(sentence, values)["status"] == ("abstained" if n < 3 else "unsolved")
    assert vote_samples(samples(*values), n, sentence=sentence) == a


@pytest.mark.parametrize("n", [2, 5, 10])
def test_two_valid_answers_use_whole_answer_fallback(n):
    sentence = "SQL Python"
    values = [None] * (n - 2) + [prediction(sentence, "SQL"), prediction(sentence, "Python")]
    assert consensus_for(sentence, values)["status"] == "abstained"
    assert vote_samples(samples(*values), n, sentence=sentence, baseline=EMPTY) == values[-2]


@pytest.mark.parametrize("n", [4, 6, 8])
def test_sixty_percent_family_can_resolve_without_an_exact_winner(n):
    sentence = "project planning"
    narrow, wide = prediction(sentence, "planning"), prediction(sentence, sentence)
    required = (3 * n + 4) // 5
    values = [narrow] * (required - 1) + [wide] + [EMPTY] * (n - required) + [None]
    assert consensus_for(sentence, values)["status"] == "accepted"
    assert vote_samples(samples(*values), n + 1, sentence=sentence) == narrow


@pytest.mark.parametrize("n", [4, 6, 8])
def test_tied_overlap_votes_use_complete_answer_fallback(n):
    sentence = "project planning"
    wide, narrow = prediction(sentence, sentence), prediction(sentence, "planning")
    for first, second in ((wide, narrow), (narrow, wide)):
        values = [first] * (n // 2) + [second] * (n // 2)
        assert consensus_for(sentence, values)["status"] == "unsolved"
        assert vote_samples(samples(*values), n, sentence=sentence) == first


@pytest.mark.parametrize("n", [3, 5, 7])
def test_odd_sample_boundary_ties_use_whole_answer_vote(n):
    sentence = "project planning"
    wide, narrow = prediction(sentence, sentence), prediction(sentence, "planning")
    for first, second in ((wide, narrow), (narrow, wide)):
        values = [first] * (n // 2) + [second] * (n // 2) + [EMPTY]
        assert consensus_for(sentence, values)["status"] == "unsolved"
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


def test_six_samples_accept_python_directly_at_four_votes(monkeypatch):
    from trf_interaction import voting
    sentence = "SQL Python Excel"
    a, b, c = prediction(sentence, "SQL"), prediction(sentence, "Python"), prediction(sentence, "Python", "Excel")
    monkeypatch.setattr(voting, "_winner", lambda *a: pytest.fail("Consensus should succeed"))
    assert vote_samples(samples(a, b, b, b, c, EMPTY), 6, sentence=sentence) == b


def test_complete_answer_tie_still_uses_sample_jaccard_before_sample_order():
    sentence = "SQL Python Excel"
    a, b, c = prediction(sentence, "SQL"), prediction(sentence, "Python"), prediction(sentence, "Python", "Excel")
    values = [a, a, b, b, c, EMPTY, EMPTY]
    assert consensus_for(sentence, values)["status"] == "unsolved"
    assert vote_samples(samples(*values), 7, sentence=sentence) == b


def test_two_of_four_positive_votes_are_insufficient_and_negatives_require_eighty_percent():
    values = [EMPTY, POSITIVE, POSITIVE, EMPTY]
    assert consensus_for("Use SQL .", values)["status"] == "unsolved"
    assert vote_samples(samples(*values), 4, sentence="Use SQL .") == EMPTY
    assert consensus_for("Use SQL .", [EMPTY] * 4 + [POSITIVE])["status"] == "negative"


def test_one_valid_sample_wins_by_fallback_only():
    values = [None, None, POSITIVE, None, None]
    assert consensus_for("Use SQL .", values)["status"] == "abstained"
    assert vote_samples(samples(*values), 5, sentence="Use SQL .", baseline=EMPTY) == POSITIVE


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
                                  "skill-trf-half-consensus-fallback-v3", "skill-trf-half-consensus-fallback-v4-iou",
                                  "skill-trf-valid-half-consensus-fallback-v5-iou"])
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


def test_partial_sampling_revotes_after_offline_replay_and_retry(sampling_fixture):
    _, roots = sampling_fixture
    negative = '{"annotated_sentence":"Use SQL ."}'
    client = SamplingClient({3: negative, 6: negative, 15: "not JSON"})
    result = runner.run(args(roots), client_factory=lambda **_: client)
    assert result["has_errors"]
    # With four valid answers the 2:2 split goes to the earliest complete answer.
    assert read_jsonl(output(result) / "predictions.jsonl")[0]["prediction"] == EMPTY
    offline = runner.run(runner.parse_args(["--run-id", "revoted", "--reaggregate-from", result["run_root"]]))
    assert read_jsonl(output(offline) / "predictions.jsonl")[0]["prediction"] == EMPTY
    retry = SamplingClient()
    resumed = runner.run(resume_args(), client_factory=lambda **_: retry)
    assert len(retry.messages) == 3 and not resumed["has_errors"]
    # The fifth answer takes SQL to three exact votes, replacing the fallback.
    assert read_jsonl(output(resumed) / "predictions.jsonl")[0]["prediction"] == POSITIVE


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
