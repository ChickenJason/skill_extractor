"""Offline independent conversations, dynamic ratings, voting and sample recovery."""

from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from common import checkpoint_log
from common.consensus import frozen_consensus
from tests.run_fixtures import header, publish_results, rebind_sampling_inputs
from common.sampling_lifecycle import GROUP
from common.io_utils import atomic_write_json, atomic_write_jsonl, load_json, read_jsonl
from helpfulness_inference import AskQwen_helpfulness, core as helpful_core
from helpfulness_inference.core import build_prompts
from helpfulness_interaction import runner, sampling_runner, sources
from common import sampling_fallback as voting
from tests.run_fixtures import inference_source

POSITIVE = {"has_skill": True, "spans": [{"start": 4, "end": 7, "text": "SQL"}]}
EMPTY = {"has_skill": False, "spans": []}


def change_json(path, mutate):
    value = load_json(path)
    mutate(value)
    atomic_write_json(path, value)


def save_source(source, *, sentence="Use SQL .", demos=None):
    if demos is None:
        demos = [
            {"idx": 10, "sentence": "SQL and SQL", "pseudo_annotation": {
                "has_skill": True, "spans": [
                    {"text": "SQL", "start": 0, "end": 3},
                    {"text": "SQL", "start": 8, "end": 11},
                ],
            }},
            {"idx": 20, "sentence": "No explicit skill", "pseudo_annotation": EMPTY},
        ]
    records = []
    for idx in (3, 1):  # The runner must sort before applying --limit.
        query = {"idx": idx, "sentence": sentence, "query_decision": {"status": "negative", "spans": []}}
        evidence = {"demonstrations": deepcopy(demos)}
        records.append({**query, **build_prompts(query, evidence),
                        "retrieval": evidence})
    atomic_write_json(source / "manifest.json", {**header(branch="helpfulness", records=records), "settings": {**inference_source("helpfulness"),
        "model": {"name": "qwen-fake", "enable_thinking": False, "structured_output": True},
        "generation": {"temperature": 0, "max_tokens": 4096,
                       "timeout_seconds": 2, "max_retries": 1},
    }})
    atomic_write_json(source / "prompts/records.json", records)
    atomic_write_jsonl(source / "predictions.jsonl", [
        {"idx": record["idx"], "sentence": sentence,
         "prediction": POSITIVE if sentence == "Use SQL ." else EMPTY} for record in records
    ])
    atomic_write_jsonl(source / "statuses.jsonl", [
        {"idx": record["idx"], "status": "complete", "error": None} for record in records
    ])
    publish_results(source)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    source = tmp_path / "source"
    save_source(source)
    monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sampling_runner, "require_credentials",
                        lambda *_args, **_kwargs: ("fake-secret", "https://invalid.local"))
    return tmp_path, source


def args(source, *extra):
    return runner.parse_args(["--run-id", "sampling", "--helpfulness-run", str(source),
                              "--limit", "1", *extra])


def resume_args(*extra):
    return runner.parse_args(["--run-id", "sampling", "--resume", *extra])


def group(result):
    return Path(result.get("run_root", result.get("preview_root"))) / GROUP


class FakeClient:
    def __init__(self, actions=None, answers=None):
        self.actions = actions or {}
        self.answers = answers
        self.messages, self.parameters = [], []
        self.sample_number = 0

    def chat(self, messages, **kwargs):
        self.messages.append(deepcopy(messages))
        self.parameters.append(kwargs)
        if len(messages) == 1:
            self.sample_number += 1
        action = self.actions.get(len(self.messages))
        if isinstance(action, BaseException):
            raise action
        if action is None:
            if len(messages) == 1:
                numbers = [int(n) for n in re.findall(r"Example (\d+):", messages[-1]["content"])]
                action = {"helpfulness": [
                    {"example_id": n, "score": (self.sample_number + n) % 5 + 1,
                     "reason": f'Sample {self.sample_number}: "example {n}".\nHelpful.'}
                    for n in reversed(numbers)
                ]}
            else:
                action = {"annotated_sentence": self.answers[self.sample_number - 1]
                          if self.answers else "Use <skill>SQL</skill> ."}
        return {"content": json.dumps(action) if isinstance(action, dict) else action,
                "usage": {"total_tokens": 7}, "attempts": 1}


@pytest.mark.parametrize("count", [1, 2, 7])
def test_independent_ratings_in_history_and_minimal_outputs(setup, monkeypatch, count):
    _, source = setup
    client = FakeClient()
    result = runner.run(args(source, "--samples", str(count)), client_factory=lambda **_: client)
    output = group(result)
    assert not result["has_errors"]
    assert [len(m) for m in client.messages] == [1, 3] * count
    for i in range(count):
        second, third = client.messages[2*i:2*i+2]
        assert third[:1] == second
        examples = third[0]["content"]
        assert 'Preliminary annotation: {"has_skill": false, "skills": []}' in examples
        assert 'Pseudo-label: ["SQL", "SQL"]' in examples
        assert examples.index("Example 1") < examples.index("Example 2")
        ratings = json.loads(third[1]["content"])["helpfulness"]
        assert ratings == [
            {"example_id": n, "score": (i + 1 + n) % 5 + 1,
             "reason": f'Sample {i + 1}: "example {n}".\nHelpful.'}
            for n in (2, 1)
        ]
        prompt = third[-1]["content"]
        assert prompt == client.messages[1][-1]["content"]
        for marker in ("SQL and SQL", "Pseudo-label:", "Sample ", "helpfulness=", "TRFs",
                       "<score from Stage 2>", "<reason from Stage 2>"):
            assert marker not in prompt
        if i:
            assert f"Sample {i}:" not in str(third)
    assert {p.name for p in output.parent.iterdir()} == {
        "manifest.json", "input_snapshot.json", "multi_sample_all",
    }
    assert {p.name for p in output.iterdir()} == {
        "checkpoints.jsonl", "predictions.jsonl", "statuses.jsonl", "voting_audit.jsonl",
    }
    rows = read_jsonl(output / "checkpoints.jsonl")
    assert len(rows) == count
    assert all(set(row) == {"idx", "sample_id", "status", "prediction", "error", "round_id", "checkpoint_sha256"} for row in rows)
    assert all(row["prediction"] == POSITIVE for row in rows)
    assert read_jsonl(output / "predictions.jsonl") == [
        {"idx": 1, "sentence": "Use SQL .", "prediction": POSITIVE},
    ]
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Completed"))
    assert not runner.run(resume_args())["has_errors"]


def test_defaults_and_overrides(setup):
    _, source = setup
    result = runner.run(args(source), preview=True)
    settings = load_json(group(result).parent / "manifest.json")["settings"]
    assert settings["samples"] == 5 and settings["generation"]["temperature"] == 0.7
    assert frozen_consensus().items() <= settings.items()
    assert "direct_iou" not in settings["aggregation"]
    assert settings["model"]["name"] == "qwen-fake"
    assert settings["generation"]["max_tokens"] == 4096
    client = FakeClient()
    online = runner.run(args(source, "--samples", "1", "--temperature", "0",
                             "--model", "overridden", "--max-tokens", "8192"), client_factory=lambda **_: client)
    settings = load_json(group(online).parent / "manifest.json")["settings"]
    assert client.parameters == [{"temperature": 0.0, "max_tokens": 8192}] * 2
    assert settings["model"]["name"] == "overridden"
    assert frozen_consensus().items() <= settings.items() and "voting" not in settings


def test_sampling_combines_consensus_and_empty_example_task(setup, monkeypatch):
    _, source = setup
    save_source(source, demos=[])
    monkeypatch.setattr("common.inference_conversation.parse_adjudication", lambda *_: pytest.fail("Unused Stage 1 parse"))
    client = FakeClient()
    result = runner.run(args(source, "--samples", "1"), client_factory=lambda **_: client)
    assert not result["has_errors"]
    assert [len(m) for m in client.messages] == [1, 3]
    assert 'Preliminary annotation: {"has_skill": false, "skills": []}' in client.messages[0][0]["content"]
    assert '"helpfulness": []' in client.messages[-1][1]["content"]
    assert "No examples are available." in client.messages[-1][0]["content"]
    assert "No examples are available." not in client.messages[-1][-1]["content"]


@pytest.mark.parametrize("stage,kind", [
    (2, "request"), (3, "request"), (2, "format"), (3, "format"),
])
def test_failed_sample_restarts_without_extra_votes(setup, stage, kind):
    _, source = setup
    action = TimeoutError("fake-secret request failed") if kind == "request" else "bad json"
    client = FakeClient({stage - 1: action})
    result = runner.run(args(source, "--samples", "2"), client_factory=lambda **_: client)
    output = group(result)
    rows = read_jsonl(output / "checkpoints.jsonl")
    assert result["has_errors"]
    assert [row["status"] for row in rows] == [kind + "_error", "complete"]
    assert len(client.messages) == stage + 1
    assert rows[0]["error"]["stage"] == f"stage{stage}"
    assert "fake-secret" not in (output / "checkpoints.jsonl").read_text(encoding="utf-8")
    assert read_jsonl(output / "predictions.jsonl")[0]["prediction"] == POSITIVE
    # Resume needs none of the baseline artifacts.
    for path in source.rglob("*.json*"):
        path.unlink()
    retry = FakeClient()
    assert not runner.run(resume_args(), client_factory=lambda **_: retry)["has_errors"]
    assert [len(m) for m in retry.messages] == [1, 3]
    assert len(read_jsonl(output / "checkpoints.jsonl")) == 2


def test_sampling_rejects_legacy_before_request_and_checks_limit_for_current(setup):
    _, source = setup
    path = source / "prompts/records.json"
    records = load_json(path)
    for record in records:
        record.pop("max_reason_words")
        record["prompts"]["stage2"] = record["prompts"]["stage2"].replace("16 words", "12 words")
    atomic_write_json(path, records)
    change_json(source / "manifest.json", lambda m: m.update(header(branch="helpfulness", records=records)))
    publish_results(source)
    original = path.read_bytes()
    for preview in (True, False):
        with pytest.raises(ValueError, match="max_reason_words"):
            runner.run(args(source, "--samples", "1"), preview=preview)
    assert path.read_bytes() == original
    save_source(source)
    original = path.read_bytes()
    ratings = {"helpfulness": [
        {"example_id": 1, "score": 5, "reason": "word " * 17},
        {"example_id": 2, "score": 3, "reason": "ok"},
    ]}
    client = FakeClient({1: ratings})
    result = runner.run(args(source, "--samples", "1"), client_factory=lambda **_: client)
    assert [len(m) for m in client.messages] == [1]
    assert "at most 16 words" in client.messages[0][-1]["content"]
    assert path.read_bytes() == original
    output = group(result)
    assert load_json(output.parent / "input_snapshot.json")["records"][0]["max_reason_words"] == 16
    row = read_jsonl(output / "checkpoints.jsonl")[0]
    assert row["status"] == "format_error" and row["error"]["stage"] == "stage2"
    rejected = read_jsonl(output.parent / "failed_responses.jsonl")[0]
    assert json.loads(rejected["raw_response"]) == ratings
    ratings["helpfulness"][0]["reason"] = "word " * 16
    retry = FakeClient({1: ratings})
    assert not runner.run(resume_args(), client_factory=lambda **_: retry)["has_errors"]
    assert len(retry.messages) == 2 and retry.messages[0] == client.messages[0]


@pytest.mark.parametrize("rating", [
    {"helpfulness": []},
    {"helpfulness": [{"example_id": 1, "score": 6, "reason": "wrong"}]},
    {"helpfulness": [{"example_id": 1, "score": True, "reason": "wrong"}]},
    {"helpfulness": [{"example_id": 99, "score": 3, "reason": "wrong"}]},
    {"helpfulness": [{"example_id": 1, "score": 3, "reason": ""}]},
    {"helpfulness": [{"example_id": 1, "score": 3, "reason": "ok"}] * 2},
])
def test_invalid_ratings_stop_before_stage3(setup, rating):
    _, source = setup
    client = FakeClient({1: rating})
    result = runner.run(args(source, "--samples", "1"), client_factory=lambda **_: client)
    assert len(client.messages) == 1
    assert read_jsonl(group(result) / "checkpoints.jsonl")[0]["status"] == "format_error"


@pytest.mark.parametrize("annotated", [
    "Use <skill>Python</skill> .", "Use <skill></skill>SQL .",
    "Use <skill><skill>SQL</skill></skill> .", "Use <skill>SQL</skill>.",
])
def test_invalid_final_spans_cannot_cast_votes(setup, annotated):
    _, source = setup
    client = FakeClient(answers=[annotated])
    result = runner.run(args(source, "--samples", "1"), client_factory=lambda **_: client)
    row = read_jsonl(group(result) / "checkpoints.jsonl")[0]
    assert row["status"] == "format_error" and row["prediction"] is None
    assert row["error"]["stage"] == "stage3"


def test_one_valid_sample_uses_fallback_without_changing_slot_count(setup, monkeypatch):
    _, source = setup
    from common import sampling_lifecycle as lifecycle
    original = lifecycle.aggregate_consensus
    counts = []

    def tracked(**kwargs):
        counts.append((kwargs["total_samples"], kwargs["config"]["min_valid_samples"]))
        return original(**kwargs)

    monkeypatch.setattr(lifecycle, "aggregate_consensus", tracked)
    original_winner = voting.answer_vote
    fallbacks = []

    def winner(rows):
        fallbacks.append(len(rows))
        return original_winner(rows)

    monkeypatch.setattr(voting, "answer_vote", winner)
    result = runner.run(args(source), client_factory=lambda **_: FakeClient(
        {i: TimeoutError("failed") for i in (3, 4, 5, 6)}, answers=["Use SQL ."],
    ))
    assert counts == [(5, 3)] and fallbacks == [1]
    assert result["has_errors"]
    # The positive baseline does not get a vote or override the new negative answer.
    assert read_jsonl(group(result) / "predictions.jsonl")[0]["prediction"] == EMPTY


def test_partial_sampling_uses_valid_answers_for_initial_offline_and_resumed_votes(setup):
    _, source = setup
    negative, positive = "Use SQL .", "Use <skill>SQL</skill> ."
    client = FakeClient({9: TimeoutError("failed")}, answers=[negative, negative, positive, positive])
    result = runner.run(args(source), client_factory=lambda **_: client)
    assert result["has_errors"]
    assert read_jsonl(group(result) / "predictions.jsonl")[0]["prediction"] == EMPTY
    offline = runner.run(runner.parse_args(["--run-id", "revoted", "--reaggregate-from", result["run_root"]]))
    assert read_jsonl(group(offline) / "predictions.jsonl")[0]["prediction"] == EMPTY
    retry = FakeClient(answers=[positive])
    resumed = runner.run(resume_args(), client_factory=lambda **_: retry)
    assert len(retry.messages) == 2 and not resumed["has_errors"]
    assert read_jsonl(group(resumed) / "predictions.jsonl")[0]["prediction"] == POSITIVE


@pytest.mark.parametrize("baseline", ["complete", "pending", "format_error", "invalid"])
def test_all_failures_only_fall_back_to_legal_complete_baseline(setup, baseline):
    _, source = setup
    update_baseline(source, baseline)
    if baseline == "invalid":
        with pytest.raises(ValueError):
            runner.run(args(source, "--samples", "2"), client_factory=lambda **_: pytest.fail("online"))
        return
    result = runner.run(args(source, "--samples", "2"), client_factory=lambda **_: FakeClient({
        1: TimeoutError("failed"), 2: TimeoutError("failed"),
    }))
    assert result["has_errors"]
    assert read_jsonl(group(result) / "predictions.jsonl")[0]["prediction"] == (
        POSITIVE if baseline == "complete" else None
    )
    assert read_jsonl(group(result) / "statuses.jsonl")[0]["status"] == (
        "complete" if baseline == "complete" else "technical_error"
    )


def test_failed_baseline_does_not_block_new_sampling(setup):
    _, source = setup
    update_baseline(source, "format_error")
    result = runner.run(args(source, "--samples", "1"), client_factory=lambda **_: FakeClient())
    assert not result["has_errors"]
    assert read_jsonl(group(result) / "predictions.jsonl")[0]["prediction"] == POSITIVE


@pytest.mark.parametrize("sets,expected", [
    ([{0, 1}, {0}, {1}], {0, 1}),  # Consensus can combine spans across samples.
    ([set()] * 5, set()),
    ([{0}, {1}, {2}], {0}),  # Whole-answer tie: earliest sample.
    ([{0}, {0, 1}, {1, 2}, {2}, set()], {0, 1}),  # Jaccard breaks tie before order.
])
def test_shared_voting_integration(setup, sets, expected):
    _, source = setup
    words = ["SQL", "Python", "Java"]
    sentence = " and ".join(words)
    save_source(source, sentence=sentence)
    answers = [" and ".join(f"<skill>{w}</skill>" if i in chosen else w
                            for i, w in enumerate(words)) for chosen in sets]
    result = runner.run(args(source, "--samples", str(len(sets))),
                        client_factory=lambda **_: FakeClient(answers=answers))
    assert not hasattr(sampling_runner, "vote_samples")
    prediction = read_jsonl(group(result) / "predictions.jsonl")[0]["prediction"]
    assert {s["text"] for s in prediction["spans"]} == {words[i] for i in expected}
    assert prediction["has_skill"] == bool(expected)


@pytest.mark.parametrize("persisted", [1, 2, 3])
@pytest.mark.parametrize("after_commit", [False, True])
def test_checkpoint_interruption_and_output_rebuild(setup, monkeypatch, persisted, after_commit):
    _, source = setup
    save = checkpoint_log.append_jsonl

    def interrupt(path, row):
        if row["sample_id"] == persisted:
            if after_commit:
                save(path, row)
            raise KeyboardInterrupt()
        save(path, row)

    monkeypatch.setattr(checkpoint_log, "append_jsonl", interrupt)
    with pytest.raises(KeyboardInterrupt):
        runner.run(args(source, "--samples", "3"), client_factory=lambda **_: FakeClient())
    monkeypatch.setattr(checkpoint_log, "append_jsonl", save)
    retry = FakeClient()
    result = runner.run(resume_args(), client_factory=lambda **_: retry)
    assert not result["has_errors"]
    assert len(retry.messages) == 2 * (3 - persisted + (not after_commit))
    assert read_jsonl(group(result) / "predictions.jsonl")[0]["prediction"] == POSITIVE


@pytest.mark.parametrize("stage", [2, 3])
def test_interruption_inside_sample_restarts_only_that_sample(setup, stage):
    project, source = setup
    with pytest.raises(KeyboardInterrupt):
        runner.run(args(source, "--samples", "2"),
                   client_factory=lambda **_: FakeClient({1 + stage: KeyboardInterrupt()}))
    output = project / "output/helpfulness_interaction/sampling/multi_sample_all"
    assert [row["status"] for row in read_jsonl(output / "checkpoints.jsonl")] == [
        "complete", "pending",
    ]
    assert read_jsonl(output / "predictions.jsonl")[0]["prediction"] is None
    retry = FakeClient()
    assert not runner.run(resume_args(), client_factory=lambda **_: retry)["has_errors"]
    assert [len(m) for m in retry.messages] == [1, 3]


def test_snapshot_ignores_unused_retrieval_metadata(setup):
    _, source = setup

    def mutate(records):
        for record in records:
            record["retrieval"]["unused_nearest"] = "irrelevant"
            for demo in record["retrieval"]["demonstrations"]:
                demo["consistency"] = {"old_formula": "not used"}

    change_json(source / "prompts/records.json", mutate)
    changed = load_json(source / "prompts/records.json")
    change_json(source / "manifest.json", lambda m: m.update(header(branch="helpfulness", records=changed)))
    publish_results(source)
    result = runner.run(args(source), preview=True)
    records = load_json(group(result).parent / "input_snapshot.json")["records"]
    assert all(set(demo) == {"idx", "sentence", "pseudo_annotation"}
               for record in records for demo in record["retrieval"]["demonstrations"])
    assert all(set(record["retrieval"]) == {"demonstrations"} for record in records)


def test_retry_withholds_prediction_and_only_aggregates_finished_query(setup, monkeypatch):
    _, source = setup
    seen = []
    from common import sampling_lifecycle as lifecycle
    vote = lifecycle.project

    def tracked(record, rows, manifest):
        seen.append((record["idx"], [s["status"] for s in rows]))
        return vote(record, rows, manifest)

    monkeypatch.setattr(lifecycle, "project", tracked)
    result = runner.run(args(source, "--samples", "2", "--limit", "2"),
                        client_factory=lambda **_: FakeClient({1: TimeoutError("retry")}))
    assert seen == [(1, ["request_error", "complete"]), (3, ["complete"] * 2)]
    output = group(result)

    def check_pending(*_):
        assert read_jsonl(output / "predictions.jsonl")[0]["prediction"] is None
        assert read_jsonl(output / "statuses.jsonl")[0]["status"] == "pending"

    class Retry(FakeClient):
        def chat(self, messages, **kwargs):
            check_pending()
            return super().chat(messages, **kwargs)

    assert not runner.run(resume_args(), client_factory=lambda **_: Retry())["has_errors"]


def test_parse_once_no_audit_and_offline_reaggregate(setup, monkeypatch):
    _, source = setup
    from common.consensus import aggregation as consensus
    monkeypatch.setattr(consensus, "uncertainty_record", lambda *a: pytest.fail("Audit"))
    original = AskQwen_helpfulness.parse_response_with_reconstruction
    calls = []

    def tracked(content, sentence):
        calls.append((content, sentence))
        return original(content, sentence)

    monkeypatch.setattr(AskQwen_helpfulness, "parse_response_with_reconstruction", tracked)
    result = runner.run(args(source, "--samples", "2"),
                        client_factory=lambda **_: FakeClient())
    assert len(calls) == 2
    monkeypatch.setattr(AskQwen_helpfulness, "parse_response_with_reconstruction",
                        lambda content, sentence: pytest.fail("Reparse"))
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Offline"))
    assert not runner.run(resume_args())["has_errors"]
    revoted = runner.run(runner.parse_args([
        "--run-id", "revoted", "--reaggregate-from", result["run_root"],
    ]))
    assert not revoted["has_errors"]
    assert read_jsonl(group(revoted) / "predictions.jsonl") == read_jsonl(group(result) / "predictions.jsonl")
    settings = load_json(group(revoted).parent / "manifest.json")["settings"]
    assert frozen_consensus().items() <= settings.items()
    with pytest.raises(ValueError, match="cannot resume"):
        runner.run(runner.parse_args(["--run-id", "revoted", "--resume"]))


def test_preview_and_prepared_resume_without_source(setup, monkeypatch):
    _, source = setup

    def missing(*_args, **_kwargs):
        raise ValueError("missing credentials")

    monkeypatch.setattr(sampling_runner, "require_credentials", missing)
    preview = runner.run(args(source, "--samples", "1"), preview=True)
    assert read_jsonl(group(preview) / "predictions.jsonl")[0]["prediction"] is None
    with pytest.raises(ValueError, match="preview"):
        runner.run(resume_args(), preview=True)
    with pytest.raises(ValueError, match="preview"):
        runner.run(runner.parse_args(["--run-id", "revoted", "--reaggregate-from",
                                      str(group(preview).parent)]), preview=True)
    with pytest.raises(ValueError, match="Preview"):
        runner.run(runner.parse_args(["--run-id", "revoted", "--reaggregate-from",
                                      str(group(preview).parent)]))
    with pytest.raises(ValueError, match="credentials"):
        runner.run(args(source, "--samples", "1"))
    with pytest.raises(FileExistsError):
        runner.run(args(source))
    with pytest.raises(ValueError, match="attempted"):
        runner.run(runner.parse_args(["--run-id", "revoted", "--reaggregate-from",
                                      str(group(preview).parent.parent.parent / "sampling")]))
    (source / "manifest.json").unlink()
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_args, **_kwargs: ("fake", "https://invalid.local"))
    assert not runner.run(resume_args(), client_factory=lambda **_: FakeClient())["has_errors"]


@pytest.mark.parametrize("extra", [
    ["--samples", "4"], ["--temperature", "0"], ["--limit", "2"], ["--model", "changed"],
    ["--max-tokens", "1"], ["--helpfulness-run", "changed"],
])
def test_resume_rejects_parameter_conflicts(setup, extra):
    _, source = setup
    runner.run(args(source, "--samples", "1"), client_factory=lambda **_: FakeClient())
    with pytest.raises(ValueError, match="conflicts"):
        runner.run(resume_args(*extra))


@pytest.mark.parametrize("damage", ["duplicate", "missing", "prediction", "truncated", "slot"])
def test_checkpoint_integrity_before_credentials(setup, monkeypatch, damage):
    _, source = setup
    result = runner.run(args(source, "--samples", "1"), client_factory=lambda **_: FakeClient())
    path = group(result) / "checkpoints.jsonl"
    rows = read_jsonl(path)
    if damage == "duplicate":
        rows.append(rows[0])
    elif damage == "missing":
        rows = []
    elif damage == "prediction":
        rows[0]["prediction"]["spans"][0]["text"] = "wrong"
    elif damage == "slot":
        rows[0]["sample_id"] = 2
    atomic_write_jsonl(path, rows)
    if damage == "truncated":
        path.write_text('{"idx":', encoding="utf-8")
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Before credentials"))
    with pytest.raises(ValueError):
        runner.run(resume_args())


@pytest.mark.parametrize("old_error", [
    "missing", None, "legacy description", {}, {"message": "failed"},
    {"stage": "unknown", "type": 42, "message": None},
])
def test_resume_rejects_invalid_checkpoint_error(setup, old_error):
    _, source = setup
    result = runner.run(args(source, "--samples", "2"),
                        client_factory=lambda **_: FakeClient({1: TimeoutError("failed")}))
    path = group(result) / "checkpoints.jsonl"
    rows = read_jsonl(path)
    if old_error == "missing":
        rows[0].pop("error")
    else:
        rows[0]["error"] = old_error
    atomic_write_jsonl(path, rows)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="checkpoint"):
        runner.run(resume_args(), client_factory=lambda **_: pytest.fail("No calls"))
    assert path.read_bytes() == before


def test_sampling_reuses_frozen_stage3_after_template_change(setup, monkeypatch):
    _, source = setup
    client = FakeClient({3: TimeoutError("retry")})
    result = runner.run(args(source, "--samples", "2"), client_factory=lambda **_: client)
    assert result["has_errors"]
    root = group(result).parent
    snapshot = root / "input_snapshot.json"
    before = snapshot.read_bytes()
    monkeypatch.setattr(helpful_core, "build_stage3_prompt", lambda *_: pytest.fail("Re-render"))
    retry = FakeClient()
    assert not runner.run(resume_args(), client_factory=lambda **_: retry)["has_errors"]
    assert len(retry.messages) == 2
    assert retry.messages[-1][-1] == client.messages[1][-1]
    assert snapshot.read_bytes() == before


@pytest.mark.parametrize("damage", ["schema", "missing", "sentence", "empty_prompt", "mapping", "pseudo"])
def test_bad_source_does_not_create_run(setup, damage):
    project, source = setup
    path = source / "prompts/records.json"
    if damage == "schema":
        change_json(source / "manifest.json", lambda m: m.update(schema_version=1))
    elif damage == "missing":
        path.unlink()
    else:
        def mutate(records):
            r = next(row for row in records if row["idx"] == 1)
            if damage == "sentence":
                r["sentence"] = "changed"
            elif damage == "empty_prompt":
                r["prompts"]["stage1"] = ""
            elif damage == "mapping":
                r["example_id_map"].reverse()
            else:
                r["retrieval"]["demonstrations"][0]["pseudo_annotation"]["spans"][0]["text"] = None
        change_json(path, mutate)
    with pytest.raises(ValueError):
        runner.run(args(source), preview=True)
    assert not (project / "output/helpfulness_interaction/.previews/sampling").exists()


@pytest.mark.parametrize("field", [
    "sampling_version", "input_sha256", "parser_version", "voting_version", "branch",
])
def test_resume_rejects_incompatible_manifest(setup, monkeypatch, field):
    _, source = setup
    result = runner.run(args(source, "--samples", "1"), client_factory=lambda **_: FakeClient())
    path = group(result).parent / "manifest.json"
    change_json(path, lambda x: x.update({field: "changed"}))
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("Before credentials"))
    with pytest.raises(ValueError):
        runner.run(resume_args())


@pytest.mark.parametrize("option,value", [
    ("temperature", "-1"), ("temperature", "nan"), ("temperature", "inf"),

])
def test_invalid_generation_creates_no_run(setup, option, value):
    project, source = setup
    with pytest.raises(ValueError):
        runner.run(args(source, "--" + option, value), preview=True)
    assert not (project / "output/helpfulness_interaction/.previews/sampling").exists()


@pytest.mark.parametrize("extra", [
    ["--iou-threshold", "0.4"], ["--samples", "0"], ["--samples", "1.5"], ["--limit", "0"], ["--max-tokens", "0"],
    ["--scope", "disagree"], ["--variant", "self_reflection", "--samples", "2"],
    ["--reflection-rounds", "1"],
    ["--reaggregate-from", "source"],
])
def test_invalid_cli_combinations(setup, extra):
    _, source = setup
    with pytest.raises(SystemExit):
        args(source, *extra)


@pytest.mark.parametrize("has_errors", [False, True])
def test_cli_exit_status(monkeypatch, has_errors):
    monkeypatch.setattr(runner, "run", lambda *a, **kw: {"has_errors": has_errors})
    assert runner.main(["--run-id", "cli", "--helpfulness-run", "source"]) == int(has_errors)


def test_powershell_forwards_zero_temperature_and_other_options(setup, tmp_path):
    _, source = setup
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        pytest.skip("PowerShell is unavailable")
    output = tmp_path / "captured.json"
    capture = tmp_path / "capture.ps1"
    capture.write_text("$args | ConvertTo-Json -Compress | Set-Content -LiteralPath '"
                       + str(output).replace("'", "''") + "'\n$global:LASTEXITCODE = 0\n", encoding="utf-8")
    script = PROJECT_ROOT / "scripts/helpfulness_interaction/run.ps1"
    result = subprocess.run([
        shell, "-NoProfile", "-NonInteractive", "-File", str(script),
        "-RunId", "capture", "-HelpfulnessRun", str(source), "-Variant", "multi_sample",
        "-Scope", "all", "-Samples", "4", "-Temperature", "0",
        "-Limit", "2", "-MaxTokens", "8192", "-Model", "custom", "-NoProgress", "-Workers", "4",
        "-PythonExecutable", str(capture),
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    cli = json.loads(output.read_text(encoding="utf-8-sig"))
    parsed = runner.parse_args(cli[1:])
    assert parsed.workers == 4
    assert parsed.samples == 4 and parsed.temperature == 0
    assert parsed.limit == 2 and parsed.max_tokens == 8192 and parsed.model == "custom"
    assert parsed.no_progress and parsed.variant == "multi_sample" and parsed.scope == "all"


def test_current_source_is_readable_without_retrieval(setup):
    _, source = setup
    records = sources.source_inputs(source, 1, load_json(source / "manifest.json"))
    assert len(records) == 1 and "prompt_version" not in records[0]


def test_sampling_resume_and_offline_votes_do_not_render_prompts(setup, monkeypatch):
    _, source = setup
    first = runner.run(args(source, "--samples", "2"), client_factory=lambda **_: FakeClient())
    root = Path(first["run_root"])
    original = load_json(root / "manifest.json")
    monkeypatch.setattr(helpful_core, "build_stage3_prompt", lambda *_: pytest.fail("Re-render"))
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_: pytest.fail("Offline"))
    assert not runner.run(resume_args())["has_errors"]
    resumed = load_json(root / "manifest.json")
    result = runner.run(runner.parse_args(["--run-id", "rerank", "--reaggregate-from", str(root)]))
    saved = load_json(Path(result["run_root"]) / "manifest.json")
    assert load_json(root / "manifest.json") == resumed
    assert saved["input_sha256"] == resumed["input_sha256"] == original["input_sha256"]
    for manifest in (saved, resumed, original):
        assert not {"prompts_sha256", "template_sha256"} & manifest.keys()
    assert read_jsonl(group(result) / "predictions.jsonl") == read_jsonl(group(first) / "predictions.jsonl")
    assert "sampling_version" not in saved and "sampling_version" not in original


@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("damage", ["stage2", "stage3", "max_reason_words"])
def test_sampling_rejects_legacy_baseline_before_output(setup, monkeypatch, preview, damage):
    project, source = setup
    path = source / "prompts/records.json"
    records = load_json(path)
    if damage == "max_reason_words":
        records[0].pop(damage)
    else:
        records[0]["prompts"][damage] = "Task with missing output constraints"
    atomic_write_json(path, records)
    before = path.read_bytes()
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_: pytest.fail("Premature request"))
    with pytest.raises(ValueError):
        runner.run(args(source), preview=preview)
    assert path.read_bytes() == before
    assert not (project / "output").exists()


@pytest.mark.parametrize("fault,error", [
    ("bool_id", "mapping"), ("demo_idx", "mapping"), ("duplicate", "duplicate idx"),
    ("max_reason_words", "max_reason_words"), ("stage2", "Stage 2"), ("stage3", "Stage 3"),
])
def test_s16_reject_malformed_tasks_even_with_matching_input_digest(setup, monkeypatch, fault, error):
    _, source = setup
    root = Path(runner.run(args(source), client_factory=lambda **_: FakeClient())["run_root"])
    monkeypatch.setattr(sampling_runner, "require_credentials", lambda *_: pytest.fail("online"))
    prompts = load_json(source / "prompts/records.json")
    frozen = load_json(root / "input_snapshot.json")
    for record in (next(r for r in prompts if r["idx"] == 3), frozen["records"][0]):
        if fault == "bool_id":
            record["example_id_map"][0]["example_id"] = True
        elif fault == "demo_idx":
            record["example_id_map"][0]["demo_idx"] += 1
        elif fault == "duplicate":
            demos = record["retrieval"]["demonstrations"]
            demos[1]["idx"] = demos[0]["idx"]
            record["example_id_map"] = helpful_core.example_id_map(record["retrieval"])
        elif fault == "max_reason_words":
            record.pop(fault)
        else:
            record["prompts"][fault] = ("Missing output constraints" if fault == "stage2"
                                        else "No annotation instructions\nTarget sentence: x")
    rebind_sampling_inputs(source, prompts, root, frozen)
    for opts in (args(source, "--run-id", "new"), resume_args(),
                 runner.parse_args(["--run-id", "derived", "--reaggregate-from", str(root)])):
        with pytest.raises(ValueError, match=error):
            runner.run(opts)
    assert not (root.parent / "new").exists() and not (root.parent / "derived").exists()


def test_legacy_like_example_text_does_not_rewrite_frozen_tasks(setup):
    _, source = setup
    path = source / "prompts/records.json"
    records = load_json(path)
    for record in records:
        record["prompts"]["stage2"] = "Example 1 (helpfulness=<score from Stage 2>)\n" + record["prompts"]["stage2"]
        record["prompts"]["stage3"] = record["prompts"]["stage3"].replace(
            "No skill here .", "Example 1 (helpfulness=<score from Stage 2>)")
        record["prompts"]["stage3"] = "<reason from Stage 2>\n" + record["prompts"]["stage3"]
        assert "<score from Stage 2>" in record["prompts"]["stage3"]
    atomic_write_json(path, records)
    result = runner.run(args(source, "--samples", "1"), preview=True)
    saved = load_json(Path(result["preview_root"]) / "input_snapshot.json")
    assert saved["records"][0]["prompts"] == records[1]["prompts"]


def test_offline_voting_rejects_older_attempted_slots(setup):
    _, source = setup
    first = runner.run(args(source, "--samples", "2"),
                       client_factory=lambda **_: FakeClient({1: TimeoutError("retry")}))
    assert first["has_errors"]
    root = Path(first["run_root"])
    path = group(first) / "checkpoints.jsonl"
    earlier = path.read_bytes()
    assert not runner.run(resume_args(), client_factory=lambda **_: FakeClient())["has_errors"]
    path.write_bytes(earlier)
    with pytest.raises(ValueError, match="checkpoint progress"):
        runner.run(runner.parse_args(["--run-id", "rejected", "--reaggregate-from", str(root)]))
    assert path.read_bytes() == earlier and not (root.parent / "rejected").exists()


def test_preview_catalogue_matches_projection_files(setup):
    from common.run_contract import published_result
    _, source = setup
    result = runner.run(args(source, "--samples", "2"), preview=True)
    root = Path(result["preview_root"])
    manifest = load_json(root / "manifest.json")
    assert manifest["status"] == "preview"
    for name in ("predictions.jsonl", "statuses.jsonl"):
        assert published_result(root, manifest, f"{GROUP}/{name}")

def update_baseline(source, status):
    predictions, statuses = (read_jsonl(source / name) for name in ("predictions.jsonl", "statuses.jsonl"))
    for pred, state in zip(predictions, statuses):
        if pred["idx"] == 1 and status != "complete":
            if status == "invalid":
                pred["prediction"] = {"has_skill": True, "spans": []}
            else:
                pred["prediction"] = None
                state["status"] = status
                if status in ("request_error", "format_error"):
                    state["error"] = {"stage": "stage2", "type": "TimeoutError", "message": "fixture"}
    atomic_write_jsonl(source / "predictions.jsonl", predictions)
    atomic_write_jsonl(source / "statuses.jsonl", statuses)
    publish_results(source)
