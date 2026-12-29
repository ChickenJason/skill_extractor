"""Offline source validation and independent Stage 4 experiments with a fake client."""

import json
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

if str(CODE_ROOT := Path(__file__).resolve().parents[1] / "code") not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.initial_assessment import consensus_answer
from common.io_utils import atomic_write_json, atomic_write_jsonl, load_json, read_jsonl
from common.qwen_client import QwenRequestError
from common.skill_spans import parse_response_with_reconstruction
from demo_retrieval.ranking import ranking_metadata
from helpfulness_inference.core import build_prompts as helpful_prompts
from trf_inference.core import build_prompts as trf_prompts
from trf_interaction import core, runner, sources
from trf_interaction.AskQwen_interaction import run_stage4

from tests.run_fixtures import header, inference_source, publish_results


def raw(content):
    return {"content": content, "finish_reason": "stop", "latency_ms": 5, "attempts": 1,
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}}


def tagged(sentence, spans):
    return json.dumps({"annotated_sentence": core.annotate(sentence, {"spans": spans})})


def span(sentence, start, end):
    return {"start": start, "end": end, "text": sentence[start:end]}


def source_fixture(root):
    """5 common valid (3 disagree), plus one failure in each branch."""
    demos = []
    for idx, sentence, spans in [(200, "SQL and SQL", [span("SQL and SQL", 0, 3), span("SQL and SQL", 8, 11)]),
                                  (201, "Nothing required .", [])]:
        demos.append({"idx": idx, "sentence": sentence, "decision_status": "accepted" if spans else "negative",
                      "similarity": .9 if spans else .8,
                      "consistency": {"ranking_rule": "span_f1", "formula": "fixture", "score": .8},
                      "pseudo_annotation": {"has_skill": bool(spans), "spans": spans}})
    queries = ["Use SQL .", "Use SQL .", "Project Management .", "SQL and SQL", "None .", "SQL .", "SQL ."]
    result = {}
    for branch in ("trf", "helpfulness"):
        directory = root / branch
        predictions, statuses, processes, snapshots, prompt_rows = [], [], [], [], []
        for idx, sentence in enumerate(queries, 1):
            selected = deepcopy(demos if idx != 5 else [])
            if branch == "trf":
                for demo in selected:
                    del demo["pseudo_annotation"]
                    demo["trfs"] = [{"word": "skills", "similarity": .8}]
            evidence = {"nearest": selected, "demonstrations": selected}
            query = {"idx": idx, "sentence": sentence}
            target = {**query, "query_decision": {"status": "negative", "spans": []}}
            if branch == "trf":
                prompts = trf_prompts(target, evidence)
                mapping = None
            else:
                built = helpful_prompts(target, evidence)
                prompts, mapping = built["prompts"], built["example_id_map"]
            if idx in (1, 2):
                spans = [span(sentence, 4, 7)]
            elif idx == 3:
                spans = [span(sentence, 0, 18 if branch == "trf" else 7)]
            elif idx == 4:
                spans = [span(sentence, 0, 3), span(sentence, 8, 11)] if branch == "trf" else [span(sentence, 8, 11)]
            else:
                spans = []
            if idx == 2 and branch == "helpfulness":
                spans = []
            prediction, audit = parse_response_with_reconstruction(tagged(sentence, spans), sentence)
            ratings = {"helpfulness": [{"example_id": i, "score": 4, "reason": f"Peer reason {i}."}
                                        for i in range(1, len(selected) + 1)]}
            responses = {"stage1": consensus_answer(target),
                         "stage2": raw(json.dumps(ratings) if branch == "helpfulness" else '{"trfs":["skills"]}'),
                         "stage3": raw(tagged(sentence, spans))}
            parsed = {"stage1": {"has_skill": False, "skills": [], "validation_status": "valid"},
                      "stage2": ratings if branch == "helpfulness" else None,
                      "stage3": {**prediction, "reconstruction": audit}}
            status, error = "complete", None
            if branch == "trf" and idx == 6:
                status, prediction = "format_error", None
                error = {"stage": "stage3", "type": "ValueError", "message": "fixture changed text"}
                responses["stage3"] = raw('{"annotated_sentence":"changed text"}')
                parsed["stage3"] = None
            if branch == "helpfulness" and idx == 7:
                status, prediction = "format_error", None
                error = {"stage": "stage2", "type": "ValueError", "message": "fixture bad rating"}
                responses["stage2"] = raw('{"helpfulness":[]}')
                responses["stage3"] = None
                parsed["stage2"] = parsed["stage3"] = None
            predictions.append({**query, "prediction": prediction})
            statuses.append({"idx": idx, "status": status, "error": error})
            processes.append({"idx": idx, "retrieval": evidence,
                              "responses": responses, "parsed": parsed, "example_id_map": mapping})
            snapshots.append({**target, "retrieval": evidence, "prompts": prompts})
            prompt_rows.append({"idx": idx, "prompts": prompts})
        settings = {**inference_source(branch, ranking_rule="span_f1"), "model": {"name": "fixture-qwen", "enable_thinking": False, "structured_output": True},
                    "generation": {"temperature": 0., "max_tokens": 1024, "timeout_seconds": 120., "max_retries": 5}}
        manifest = {**header(branch=branch, records=snapshots), "run_id": branch, "status": "completed_with_errors", "settings": settings,
                    "summary": {"expected_queries": 7, "statuses": {"complete": 6, "format_error": 1}}}
        atomic_write_json(directory / "manifest.json", manifest)
        atomic_write_json(directory / "prompts/records.json", snapshots)
        for name, rows in (("predictions", predictions), ("statuses", statuses), ("process", processes), ("prompts", prompt_rows)):
            atomic_write_jsonl(directory / f"{name}.jsonl", rows)
        publish_results(directory)
        result[branch] = directory
    return result


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    roots = source_fixture(tmp_path / "sources")
    monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: ("fake-secret", "https://invalid.local"))
    return tmp_path, roots


def args(roots, *extra):
    return runner.parse_args(["--run-id", "experiment", "--trf-run", str(roots["trf"]),
                              "--helpfulness-run", str(roots["helpfulness"]), *extra])


def track_reflection_calls(monkeypatch, reflection, stage2_parser):
    from common import reflection_executor, reflection_state

    counts = Counter()

    def track(module, name, key):
        original = getattr(module, name)

        def counted(*args, **kwargs):
            counts[key] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)

    track(reflection, stage2_parser, "stage2")
    track(reflection_state, "_stage3_payload", "saved_stage3")
    track(reflection_executor, "parse_stage3_with_annotation", "stage3")
    track(reflection_state, "render_reflection_messages", "messages")
    return counts


def extract_workspace_stage3(messages):
    if len(messages) in (5, 7):
        return messages[-2]["content"]
    if len(messages) > 1:
        for line in messages[1]["content"].splitlines():
            if line.startswith("stage3:"):
                payload = json.loads(line.split(":", 1)[1].strip())
                return json.dumps(
                    {"annotated_sentence": payload["annotated_sentence"]},
                    ensure_ascii=False,
                )
    return None


def remember_workspace_stage3(messages, cache):
    if cache is None or len(messages) != 3:
        return
    current = extract_workspace_stage3(messages)
    prefix = messages[0]["content"]
    if current is not None and prefix not in cache:
        cache[prefix] = current


def workspace_stage3_reply(messages, cache=None):
    remember_workspace_stage3(messages, cache)
    current = extract_workspace_stage3(messages)
    if len(messages) in (5, 7):
        return current
    if cache is not None and messages[0]["content"] in cache:
        return cache[messages[0]["content"]]
    if current is None:
        raise KeyError("missing stage3 workspace")
    return current


def rendered_reflection_stage(messages):
    if len(messages) != 3:
        return None
    task = messages[-1]["content"]
    if (
        "reassess relevant TRFs" in task
        or "exactly helpfulness" in task
        or "reassess how helpful each example" in task
        or 'Return only JSON: {"helpfulness":[]}' in task
    ):
        return 1
    if "exactly annotated_sentence" in task or "recheck missing" in task:
        return 2
    raise KeyError("unrecognized reflection stage task")


class Client:
    def __init__(self, actions=None):
        self.messages, self.parameters = [], []
        self.actions = actions or {}
        self._baseline_stage3 = {}

    def chat(self, messages, **kwargs):
        self.messages.append(deepcopy(messages))
        self.parameters.append(kwargs)
        remember_workspace_stage3(messages, self._baseline_stage3)
        action = self.actions.get(len(self.messages))
        if isinstance(action, Exception):
            raise action
        if action is not None:
            return raw(action)
        if len(messages) == 3:
            stage = rendered_reflection_stage(messages)
            if stage == 1:
                return raw('{"trfs":["analysis"]}')
        return raw(workspace_stage3_reply(messages, self._baseline_stage3))


def test_six_independent_groups_and_scope_only_scheduling(fixture):
    _, roots = fixture
    client = Client()
    result = runner.run(args(roots), client_factory=lambda **_: client)
    assert result["cohort"]["N"] == 5
    assert result["cohort"]["D"] == 3
    assert result["cohort"]["disagreements"] == [2, 3, 4]
    assert result["cohort"]["planned_logical_calls"] == 16
    assert len(client.messages) == 34
    assert result["logical_calls_all_attempts"] == 16
    assert result["usage_all_attempts"]["total_tokens"] == 16 * 5
    assert all(p == {"temperature": 0., "max_tokens": 1024} for p in client.parameters)
    run_root = Path(result["run_root"])
    frozen = load_json(run_root / "input_snapshot.json")
    sources.validate_snapshot(frozen)
    histories = {r["idx"]: r["trf_history"] for r in frozen["records"]}
    for group in core.groups():
        if group.startswith("self_reflection_"):
            rows = read_jsonl(run_root / group / "checkpoints.jsonl")
            expected = 6 if group.endswith("_all") else 3
            assert sum(bool(r["responses"]) for r in rows) == expected
            assert all(len(r["responses"]) == 2 for r in rows if r["status"] == "complete")
            for file in ("predictions", "statuses"):
                assert [r["idx"] for r in read_jsonl(run_root / group / f"{file}.jsonl")] == list(range(1, 8))
            assert not (run_root / group / "attempts.jsonl").exists()
            continue
        expected = 5 if group.endswith("_all") else 3
        attempts = read_jsonl(run_root / group / "attempts.jsonl")
        assert len(attempts) == expected
        for attempt in attempts:
            assert len(attempt["messages"]) == 5
            assert attempt["messages"][:-1] == histories[attempt["idx"]]
        for file in ("predictions", "statuses", "process", "prompts"):
            assert [r["idx"] for r in read_jsonl(run_root / group / f"{file}.jsonl")] == list(range(1, 8))
    for variant in ("evidence", "evidence_answer"):
        whole = load_json(run_root / f"{variant}_all/prompts/records.json")
        disagree = load_json(run_root / f"{variant}_disagree/prompts/records.json")
        for i in (1, 2, 3):
            assert whole[i]["messages"] == disagree[i]["messages"]
    manifest = load_json(run_root / "manifest.json")
    assert manifest["status"] == "completed"
    usage = manifest["reflection_usage"]
    assert usage["usage_all_attempts"]["total_tokens"] == 18 * 5
    assert [r["group"] for r in usage["usage_requests"]] == (
        ["self_reflection_all"] * 12 + ["self_reflection_disagree"] * 6
    )


def test_prompt_evidence_pseudo_offsets_and_no_peer_leakage(fixture):
    _, roots = fixture
    snapshot = sources.freeze_sources(roots["trf"], roots["helpfulness"])
    record = snapshot["records"][0]
    before = deepcopy(record)
    a = core.build_stage4_prompt(record, "evidence")
    b = core.build_stage4_prompt(record, "evidence_answer")
    c = "\n".join(core.build_reflection_prompts(record, 1).values())
    assert record == before
    assert '<skill>SQL</skill> and <skill>SQL</skill>' in a
    assert '"has_skill": false, "annotated_sentence": "Nothing required ."' in a
    assert [line for line in a.splitlines() if line.startswith("Example ")] == ["Example 1:", "Example 2:"]
    assert "example_id=" not in a and "demo_idx=" not in a
    assert "\nSentence:" not in a and "\nSentence:" not in b
    assert "Peer reason 1." in a and "Helpfulness score: 4" in a
    assert "candidate answer" not in a
    prefix, suffix = b.split("Helpfulness original Stage 3 candidate answer: ")
    _, suffix = suffix.split("and need not agree with the candidate.\n")
    assert prefix + suffix == a
    for forbidden in ("Helpfulness", "Peer reason", "demo_idx", "Pseudo-label", "disagree", "score"):
        assert forbidden not in c
    assert a.index("Target sentence:") > a.index("Peer reason 2.")
    assert "spaces before punctuation" in a
    empty = core.build_stage4_prompt(snapshot["records"][4], "evidence")
    assert "No examples are available." in empty
    assert "No examples are available." in core.build_reflection_prefix(snapshot["records"][4])
    assert "No examples are available." not in core.build_reflection_prompts(snapshot["records"][4], 1)["stage2"]


@pytest.mark.parametrize("prompt_file", ["missing", "invalid_json", "conflicting"])
def test_trf_history_uses_snapshot_without_source_prompts_jsonl(fixture, prompt_file):
    _, roots = fixture
    snapshot_path = roots["trf"] / "prompts/records.json"
    saved = load_json(snapshot_path)
    for stage in sources.STAGES:
        saved[0]["prompts"][stage] += "\nSnapshot-only wording."
    atomic_write_json(snapshot_path, saved)
    publish_results(roots["trf"])
    prompt_path = roots["trf"] / "prompts.jsonl"
    if prompt_file == "missing":
        prompt_path.unlink()
    elif prompt_file == "invalid_json":
        prompt_path.write_text("not valid JSONL", encoding="utf-8")
    else:
        atomic_write_jsonl(prompt_path, [{"idx": 999, "prompts": {"stage1": "Stale prompt"}}])

    client = Client()
    result = runner.run(args(roots, "--variant", "evidence", "--scope", "all", "--limit", "1"),
                        client_factory=lambda **_: client)
    assert result["statuses"] == {"complete": 1}
    assert len(client.messages) == 1
    prompts = saved[0]["prompts"]
    assert [m["content"] for m in client.messages[0][:-1:2]] == [
        prompts["stage1"] + "\n\n" + prompts["stage2"], prompts["stage3"]]
    frozen = load_json(Path(result["run_root"]) / "input_snapshot.json")
    assert frozen["records"][0]["trf"]["prompts"] == saved[0]["prompts"]


def test_skip_failure_resume_frozen_sources_and_changed_spans(fixture):
    _, roots = fixture
    client = Client({1: QwenRequestError("fake-secret unavailable", attempts=2, retriable=True),
                     2: '{"annotated_sentence":"Rewrite the sentence"}',
                     3: '{"annotated_sentence":"Project <skill>Management</skill> ."}'})
    result = runner.run(args(roots), client_factory=lambda **_: client)
    root = Path(result["run_root"])
    assert result["statuses"]["request_error"] == 1
    assert result["statuses"]["format_error"] == 1
    assert result["prediction_changes"] == 1
    predictions = read_jsonl(root / "evidence_all/predictions.jsonl")
    assert predictions[0]["prediction"] is None and predictions[1]["prediction"] is None
    processed = read_jsonl(root / "evidence_all/process.jsonl")
    assert all("parser_version" not in row for row in processed)
    assert processed[0]["baseline_prediction"] is not None
    assert processed[0]["prediction_origin"] == "none"
    assert processed[1]["responses"]["stage4"]["content"] == client.actions[2]
    assert processed[1]["reconstruction"]["status"] == "rejected"
    assert processed[2]["changed_spans"]["added"] == [span("Project Management .", 8, 18)]
    assert "fake-secret" not in (root / "evidence_all/attempts.jsonl").read_text()
    assert predictions[5]["prediction"] is None
    assert predictions[6]["prediction"] == {"has_skill": False, "spans": []}
    statuses = read_jsonl(root / "evidence_disagree/statuses.jsonl")
    assert statuses[0]["status"] == statuses[4]["status"] == "skipped_agreement"
    assert statuses[5]["status"] == statuses[6]["status"] == "skipped_source_invalid"
    # Damage original sources deliberately; resume must not read them.
    for path in roots.values():
        (path / "manifest.json").write_text("now changed", encoding="utf8")
    retry = Client()
    resumed = runner.run(runner.parse_args(["--run-id", "experiment", "--resume"]), client_factory=lambda **_: retry)
    assert len(retry.messages) == 2
    assert all(len(m) == 5 for m in retry.messages)
    assert resumed["logical_calls_all_attempts"] == 18
    assert resumed["format_errors_all_attempts"] == resumed["request_errors_all_attempts"] == 1
    assert "format_error" not in resumed["statuses"] and "request_error" not in resumed["statuses"]
    def forbidden():
        raise AssertionError("completed resume must not read credentials")
    old = runner.require_credentials
    runner.require_credentials = forbidden
    try:
        again = runner.run(runner.parse_args(["--run-id", "experiment", "--resume"]))
        assert again["logical_calls_all_attempts"] == 18
    finally:
        runner.require_credentials = old


def test_preview_no_credentials_and_new_run_collision(fixture, monkeypatch):
    _, roots = fixture
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("offline credential access"))
    result = runner.run(args(roots), preview=True)
    assert result["logical_calls_all_attempts"] == 0
    assert result["cohort"]["planned_logical_calls"] == 16
    with pytest.raises(FileExistsError):
        runner.run(args(roots), preview=True)
    assert load_json(Path(result["preview_root"]) / "manifest.json")["status"] == "preview"


@pytest.mark.parametrize("extra", [["--variant", "evidence"], ["--scope", "disagree"], ["--limit", "1"],
                                   ["--model", "other"], ["--max-tokens", "2048"]])
def test_resume_conflicts(fixture, extra):
    _, roots = fixture
    runner.run(args(roots), client_factory=lambda **_: Client())
    with pytest.raises(ValueError, match="conflicts"):
        runner.run(runner.parse_args(["--run-id", "experiment", "--resume", *extra]))


def mutate_json(path, callback):
    content = load_json(path)
    callback(content)
    atomic_write_json(path, content)


def mutate_rows(path, callback):
    rows = read_jsonl(path)
    callback(rows)
    atomic_write_jsonl(path, rows)
    if path.name in {"predictions.jsonl", "statuses.jsonl", "process.jsonl"}:
        publish_results(path.parent)


@pytest.mark.parametrize("rule", ["exact_votes", "span_f1", "span_jaccard"])
def test_only_the_current_ranking_metadata_is_accepted(rule):
    order = ("score_desc, similarity_desc, idx_asc" if rule == "exact_votes"
             else "score_desc, valid_votes_desc, similarity_desc, idx_asc")
    assert ranking_metadata(rule) == {"tie_break": order}
    current = {"neighbors": 50, "examples": 16, "ranking_rule": rule, **ranking_metadata(rule)}
    assert sources.validate_parameters(current) == current
    with pytest.raises(ValueError, match="unsupported retrieval"):
        sources.validate_parameters({**current, "ranking_version": "skill-trf-ranking-v3"})
    other = "span_f1" if rule == "exact_votes" else "exact_votes"
    with pytest.raises(ValueError, match="unsupported retrieval"):
        sources.validate_parameters({**current, **ranking_metadata(other)})


@pytest.mark.parametrize("branch", ["trf", "helpfulness"])
@pytest.mark.parametrize("damage", ["missing", "unknown", "wrong_status"])
def test_reject_unmarked_or_conflicting_initial_responses(fixture, branch, damage):
    _, roots = fixture

    def damage_initial(rows):
        initial = rows[0]["responses"]["stage1"]
        if damage == "missing":
            initial.pop("source")
        elif damage == "unknown":
            initial["source"] = "blind"
        else:
            initial["decision_status"] = "unsolved"

    mutate_rows(roots[branch] / "process.jsonl", damage_initial)
    with pytest.raises(ValueError, match="Stage 1 source"):
        sources.freeze_sources(roots["trf"], roots["helpfulness"])


def mark_source_pending(directory, indices):
    def predictions(rows):
        for row in rows:
            if row["idx"] in indices:
                row["prediction"] = None
    def statuses(rows):
        for row in rows:
            if row["idx"] in indices:
                row.update(status="pending", error=None)
    def processes(rows):
        for row in rows:
            if row["idx"] in indices:
                row.update(responses=dict.fromkeys(sources.STAGES), parsed=dict.fromkeys(sources.STAGES))
    mutate_rows(directory / "predictions.jsonl", predictions)
    mutate_rows(directory / "statuses.jsonl", statuses)
    mutate_rows(directory / "process.jsonl", processes)
    # Deliberately leave summary stale: it must not determine per-query eligibility.
    mutate_json(directory / "manifest.json", lambda m: m.update(status="running"))


@pytest.mark.parametrize("status", ["running", "prepared", None])
def test_source_status_is_audit_metadata(fixture, status):
    _, roots = fixture
    for branch, directory in roots.items():
        def change_manifest(manifest):
            if status is None:
                manifest.pop("status")
                manifest.pop("summary")
            else:
                manifest["status"] = status
                manifest["summary"] = {"expected_queries": 999, "statuses": {"pending": 999}}
        mutate_json(directory / "manifest.json", change_manifest)
    result = runner.run(args(roots), preview=True)
    frozen = load_json(Path(result["preview_root"]) / "input_snapshot.json")
    sources.validate_snapshot(frozen)
    assert result["cohort"]["N"] == 5 and result["cohort"]["D"] == 3
    assert result["cohort"]["planned_logical_calls"] == 16
    assert result["logical_calls_all_attempts"] == 0
    for branch in roots:
        assert frozen["sources"][branch]["manifest"].get("status") == status


@pytest.mark.parametrize("branch", ["trf", "helpfulness"])
def test_pending_source_is_skipped_and_stays_frozen_on_resume(fixture, branch):
    _, roots = fixture
    directory = roots[branch]
    original = {name: read_jsonl(directory / name)
                for name in ("predictions.jsonl", "statuses.jsonl", "process.jsonl")}
    mark_source_pending(directory, {1})
    for source in roots.values():
        def change_metadata(manifest):
            manifest.update(status="running")
            manifest.pop("summary")
        mutate_json(source / "manifest.json", change_metadata)
    client = Client({1: QwenRequestError("fixture failure", attempts=1, retriable=True)})
    result = runner.run(args(roots, "--variant", "evidence", "--scope", "all"), client_factory=lambda **_: client)
    root = Path(result["run_root"])
    assert result["cohort"]["N"] == 4 and result["cohort"]["D"] == 3
    assert result["statuses"] == {"skipped_source_invalid": 3, "request_error": 1, "complete": 3}
    frozen = load_json(root / "input_snapshot.json")
    sources.validate_snapshot(frozen)
    record = frozen["records"][0]
    assert record["ineligibility_reasons"] == [{"branch": branch, "status": "pending", "error": None}]
    assert not record["eligible"] and not record["disagrees"]
    for group in core.groups():
        if branch == "helpfulness" and group == "self_reflection_all":
            assert core.schedule(record, group) == "pending"
        else:
            assert core.schedule(record, group) == "skipped_source_invalid"
    skipped = read_jsonl(root / "evidence_all/predictions.jsonl")[0]
    assert skipped["prediction"] == record["trf"]["prediction"]
    # The source now finishes idx 1, but this run must retain its frozen exclusion.
    for name, rows in original.items():
        atomic_write_jsonl(directory / name, rows)
    mutate_json(directory / "manifest.json", lambda m: m.update(status="completed_with_errors"))
    retry = Client()
    resumed = runner.run(runner.parse_args(["--run-id", "experiment", "--resume"]), client_factory=lambda **_: retry)
    assert len(client.messages) == 4 and len(retry.messages) == 1
    assert resumed["cohort"] == result["cohort"]
    assert resumed["statuses"] == {"skipped_source_invalid": 3, "complete": 4}
    assert load_json(root / "input_snapshot.json") == frozen


def test_all_pending_sources_need_no_credentials(fixture, monkeypatch):
    _, roots = fixture
    for directory in roots.values():
        mark_source_pending(directory, set(range(1, 8)))
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("No source query is ready"))
    result = runner.run(args(roots))
    assert result["cohort"]["N"] == result["cohort"]["D"] == 0
    assert result["logical_calls_all_attempts"] == result["cohort"]["planned_logical_calls"] == 0
    assert result["statuses"] == {"skipped_source_invalid": 28}


@pytest.mark.parametrize("branch", ["trf", "helpfulness"])
@pytest.mark.parametrize("damage", ["prediction", "error", "response", "parsed"])
def test_pending_sources_still_reject_contradictory_data(fixture, branch, damage):
    _, roots = fixture
    directory = roots[branch]
    mark_source_pending(directory, {1})
    if damage == "prediction":
        mutate_rows(directory / "predictions.jsonl", lambda rows: rows[0].update(
            prediction={"has_skill": False, "spans": []}))
    elif damage == "error":
        mutate_rows(directory / "statuses.jsonl", lambda rows: rows[0].update(
            error={"stage": "stage1", "type": "RuntimeError", "message": "fixture error"}))
    elif damage == "response":
        mutate_rows(directory / "process.jsonl", lambda rows: rows[0]["responses"].update(stage1=raw("{}")))
    else:
        mutate_rows(directory / "process.jsonl", lambda rows: rows[0]["parsed"].update(stage1={}))
    with pytest.raises(ValueError):
        sources.freeze_sources(roots["trf"], roots["helpfulness"])


@pytest.mark.parametrize("damage", ["missing_prompt", "prompt_ids", "prompt_sentence", "prompt_retrieval",
                                    "prompt_content", "query", "ids",
                                    "demo", "order", "score", "mapping", "pseudo_alignment", "missing_prediction", "missing_response",
                                    "missing_file", "duplicate", "nonfinite", "parameters", "ranking_version"])
def test_source_corruption_rejected_even_outside_limit(fixture, damage):
    _, roots = fixture
    peer, trf = roots["helpfulness"], roots["trf"]
    if damage == "missing_prompt":
        (trf / "prompts/records.json").unlink()
    elif damage == "prompt_ids":
        mutate_json(trf / "prompts/records.json", lambda rows: rows[-1].update(idx=99))
    elif damage == "prompt_sentence":
        mutate_json(trf / "prompts/records.json", lambda rows: rows[-1].update(sentence="Different"))
    elif damage == "prompt_retrieval":
        mutate_json(trf / "prompts/records.json", lambda rows: rows[-1]["retrieval"][
            "demonstrations"][0].update(similarity=.1))
    elif damage == "prompt_content":
        mutate_json(trf / "prompts/records.json", lambda rows: rows[-1]["prompts"].update(stage1=""))
    elif damage == "query":
        mutate_rows(peer / "predictions.jsonl", lambda rows: rows[-1].update(sentence="Different"))
    elif damage == "ids":
        mutate_rows(peer / "predictions.jsonl", lambda rows: rows[-1].update(idx=99))
    elif damage in ("demo", "order", "score", "nonfinite"):
        def change(rows):
            retrieval = rows[-1]["retrieval"]
            for key in ("nearest", "demonstrations"):
                if damage == "order":
                    retrieval[key].reverse()
                elif damage == "score":
                    retrieval[key][0]["consistency"]["score"] = .1
                elif damage == "nonfinite":
                    retrieval[key][0]["similarity"] = float("nan")
                else:
                    retrieval[key][0]["idx"] = 999
        mutate_rows(peer / "process.jsonl", change)
    elif damage == "mapping":
        mutate_rows(peer / "process.jsonl", lambda rows: rows[-1].update(example_id_map=[]))
    elif damage == "pseudo_alignment":
        mutate_rows(peer / "process.jsonl", lambda rows: rows[-1]["retrieval"]["demonstrations"][0][
            "pseudo_annotation"]["spans"][0].update(start=1))
    elif damage == "missing_prediction":
        mutate_rows(peer / "predictions.jsonl", lambda rows: rows[-2].pop("prediction"))
    elif damage == "missing_response":
        mutate_rows(trf / "process.jsonl", lambda rows: rows[-1]["responses"].update(stage1=None))
    elif damage == "missing_file":
        (peer / "statuses.jsonl").unlink()
    elif damage == "duplicate":
        mutate_rows(peer / "statuses.jsonl", lambda rows: rows.append(deepcopy(rows[0])))
    elif damage == "parameters":
        mutate_json(peer / "manifest.json", lambda m: m["settings"]["retrieval"].update(examples=17))
    elif damage == "ranking_version":
        mutate_json(peer / "manifest.json", lambda m: m["settings"]["retrieval"].update(ranking_version="old"))
    with pytest.raises((ValueError, FileNotFoundError)):
        sources.freeze_sources(trf, peer, limit=1)


def test_metadata_tolerance_and_limit(fixture):
    _, roots = fixture
    def change(rows):
        for r in rows:
            for key in ("nearest", "demonstrations"):
                for demo in r["retrieval"][key]:
                    demo["similarity"] += 5e-13
    mutate_rows(roots["helpfulness"] / "process.jsonl", change)
    snapshot = sources.freeze_sources(roots["trf"], roots["helpfulness"], limit=1)
    assert len(snapshot["records"]) == 1 and snapshot["source_query_count"] == 7
    assert core.cohort(snapshot["records"], core.groups())["planned_logical_calls"] == 4


@pytest.mark.parametrize("branch", ["trf", "helpfulness"])
def test_saved_predictions_are_used_without_comparing_original_response(fixture, branch):
    _, roots = fixture
    saved = {"has_skill": False, "spans": []}
    mutate_rows(roots[branch] / "predictions.jsonl", lambda rows: rows[0].update(prediction=saved))
    frozen = sources.freeze_sources(roots["trf"], roots["helpfulness"])
    sources.validate_snapshot(frozen)
    record = frozen["records"][0]
    assert record["eligible"] and record["disagrees"]
    assert record[branch]["prediction"] == saved
    # Historical raw and parsed Stage 3 data still say SQL; prediction is authoritative.
    assert record[branch]["parsed"]["stage3"]["has_skill"] is True
    assert "<skill>SQL</skill>" in record[branch]["responses"]["stage3"]["content"]
    if branch == "helpfulness":
        prompt = core.build_stage4_prompt(record, "evidence_answer")
        assert 'candidate answer: {"annotated_sentence": "Use SQL ."}' in prompt


def test_source_responses_are_not_reparsed_during_run_or_resume(fixture):
    _, roots = fixture
    mutate_rows(roots["trf"] / "predictions.jsonl", lambda rows: rows[0].update(
        prediction={"has_skill": False, "spans": []}))
    for branch, directory in roots.items():
        def change_process(rows, branch=branch):
            rows[0]["responses"]["stage3"]["content"] = f"Original {branch} Stage 3 prose, not JSON."
            rows[0]["parsed"]["stage3"] = {"historical_audit": "retained without comparison"}
            if branch == "helpfulness":
                rows[0]["responses"]["stage2"]["content"] = "Original rating prose, not JSON."
                rows[0]["parsed"]["stage2"]["helpfulness"][0].update(score=1, reason="Saved first reason.")
                rows[0]["parsed"]["stage2"]["helpfulness"][1].update(score=5, reason="Saved second reason.")
        mutate_rows(directory / "process.jsonl", change_process)
    answer = tagged("Use SQL .", [span("Use SQL .", 4, 7)])
    client = Client({1: QwenRequestError("fixture failure", attempts=1, retriable=True), 2: answer})
    result = runner.run(args(roots, "--variant", "evidence_answer", "--limit", "1"),
                        client_factory=lambda **_: client)
    root = Path(result["run_root"])
    assert result["cohort"]["N"] == result["cohort"]["D"] == 1
    assert result["statuses"] == {"request_error": 1, "complete": 1}
    frozen = load_json(root / "input_snapshot.json")
    record = frozen["records"][0]
    assert record["trf_history"][-1]["content"] == "Original trf Stage 3 prose, not JSON."
    assert record["helpfulness"]["responses"]["stage2"]["content"] == "Original rating prose, not JSON."
    assert record["trf"]["parsed"]["stage3"] == {"historical_audit": "retained without comparison"}
    for messages in client.messages:
        assert messages[:-1] == record["trf_history"]
        stage4 = messages[-1]["content"]
        assert 'Helpfulness score: 1\nReason: "Saved first reason."' in stage4
        assert 'Helpfulness score: 5\nReason: "Saved second reason."' in stage4
        assert 'candidate answer: {"annotated_sentence": "Use <skill>SQL</skill> ."}' in stage4
    retry = Client({1: answer})
    resumed = runner.run(runner.parse_args(["--run-id", "experiment", "--resume"]),
                         client_factory=lambda **_: retry)
    assert len(retry.messages) == 1 and retry.messages[0] == client.messages[0]
    assert resumed["statuses"] == {"complete": 2}
    assert resumed["prediction_changes"] == 2
    assert resumed["logical_calls_all_attempts"] == 3
    assert load_json(root / "input_snapshot.json") == frozen


@pytest.mark.parametrize("branch", ["trf", "helpfulness"])
@pytest.mark.parametrize("prediction", [
    {"has_skill": "upstream", "spans": [], "upstream_note": "retained"},
    {"has_skill": True, "spans": []},
    {"has_skill": True, "spans": [{"start": 4, "end": 8, "text": "SQL"}]},
    {"has_skill": True, "spans": [{"start": -1, "end": 2, "text": "Use"},
                                   {"start": 0, "end": 3, "text": "Use"}]},
])
def test_invalid_saved_prediction_contents_are_rejected(fixture, branch, prediction):
    _, roots = fixture
    mutate_rows(roots[branch] / "predictions.jsonl", lambda rows: rows[0].update(prediction=prediction))
    with pytest.raises(ValueError):
        sources.freeze_sources(roots["trf"], roots["helpfulness"])


@pytest.mark.parametrize("annotation", [
    {"has_skill": False, "spans": [{"start": 0, "end": 3, "text": "SQL"}]},
    {"has_skill": True, "spans": [{"start": 1, "end": 3, "text": "SQL"}]},
    {"has_skill": "upstream", "spans": [], "upstream_note": "retained"},
])
def test_invalid_saved_pseudo_labels_are_rejected(fixture, annotation):
    _, roots = fixture
    def change_labels(rows):
        for key in ("nearest", "demonstrations"):
            rows[0]["retrieval"][key][0]["pseudo_annotation"] = deepcopy(annotation)
    mutate_rows(roots["helpfulness"] / "process.jsonl", change_labels)
    with pytest.raises(ValueError):
        sources.freeze_sources(roots["trf"], roots["helpfulness"])


def test_canonicalized_annotations_survive_run_and_resume(fixture):
    _, roots = fixture
    mutate_rows(roots["trf"] / "predictions.jsonl", lambda rows: rows[0]["prediction"].update(
        upstream_note="retained"))
    def reverse_label_spans(rows):
        for key in ("nearest", "demonstrations"):
            annotation = rows[0]["retrieval"][key][0]["pseudo_annotation"]
            annotation["spans"].reverse()
            annotation["upstream_note"] = "retained"
    mutate_rows(roots["helpfulness"] / "process.jsonl", reverse_label_spans)
    client = Client({1: QwenRequestError("fixture failure", attempts=1, retriable=True)})
    result = runner.run(args(roots, "--variant", "evidence_answer", "--scope", "all", "--limit", "1"),
                        client_factory=lambda **_: client)
    root = Path(result["run_root"])
    frozen = load_json(root / "input_snapshot.json")
    record = frozen["records"][0]
    assert "upstream_note" not in record["trf"]["prediction"]
    annotation = record["helpfulness"]["demonstrations"][0]["pseudo_annotation"]
    assert "upstream_note" not in annotation
    assert [s["start"] for s in annotation["spans"]] == [0, 8]
    assert '<skill>SQL</skill> and <skill>SQL</skill>' in client.messages[0][-1]["content"]
    retry = Client()
    resumed = runner.run(runner.parse_args(["--run-id", "experiment", "--resume"]),
                         client_factory=lambda **_: retry)
    assert len(retry.messages) == 1 and retry.messages[0] == client.messages[0]
    assert resumed["statuses"] == {"complete": 1}
    assert resumed["logical_calls_all_attempts"] == 2
    assert load_json(root / "input_snapshot.json") == frozen
    process = read_jsonl(root / "evidence_answer_all/process.jsonl")[0]
    assert process["baseline_prediction"] == record["trf"]["prediction"]


@pytest.mark.parametrize("content", [
    '{"has_skill":false,"annotated_sentence":"SQL and SQL"}',
    '{"annotated_sentence":"<skill>SQL and SQL"}',
    '{"annotated_sentence":"<skill></skill>SQL and SQL"}',
    '{"annotated_sentence":"<skill>SQL</skill> & SQL"}',
])
def test_stage4_tag_and_rewrite_errors(fixture, content):
    _, roots = fixture
    record = sources.freeze_sources(roots["trf"], roots["helpfulness"])["records"][3]
    response = run_stage4(Client({1: content}), core.prompt_record(record, "evidence_all"),
                          {"temperature": 0, "max_tokens": 10})
    assert response["status"] == "format_error" and response["prediction"] is None
    assert response["error"]["stage"] == "stage4"
    assert response["responses"]["stage4"]["content"] == content


def test_controlled_reconstruction_and_no_history_mutation(fixture):
    _, roots = fixture
    record = sources.freeze_sources(roots["trf"], roots["helpfulness"])["records"][0]
    prompt = core.prompt_record(record, "evidence_all")
    prompt["sentence"] = "Use SQL \x96 now ."
    before = deepcopy(prompt)
    result = run_stage4(Client({1: '{"annotated_sentence":"Use <skill>SQL</skill> - now ."}'}), prompt,
                        {"temperature": 0., "max_tokens": 1024})
    assert result["status"] == "complete"
    assert result["reconstruction"]["status"] == "projected"
    assert prompt == before


def test_new_id_overwrite_refused_and_tampered_snapshot_rejected(fixture):
    _, roots = fixture
    result = runner.run(args(roots), client_factory=lambda **_: Client())
    with pytest.raises(FileExistsError):
        runner.run(args(roots))
    path = Path(result["run_root"]) / "input_snapshot.json"
    mutate_json(path, lambda snapshot: snapshot["records"][0].update(disagrees=True))
    with pytest.raises(ValueError, match="Frozen eligibility differs"):
        runner.run(runner.parse_args(["--run-id", "experiment", "--resume"]))


@pytest.mark.parametrize("branch,stage", [("trf", "stage1"), ("trf", "stage3"),
                                          ("helpfulness", "stage2"), ("helpfulness", "stage3")])
def test_recorded_source_request_failures_skip(fixture, branch, stage):
    _, roots = fixture
    directory = roots[branch]
    mutate_rows(directory / "predictions.jsonl", lambda rows: rows[0].update(prediction=None))
    mutate_rows(directory / "statuses.jsonl", lambda rows: rows[0].update(
        status="request_error", error={"stage": stage, "type": "RuntimeError", "message": "request failed"}))
    def clear_stages(rows):
        for s in sources.STAGES[sources.STAGES.index(stage):]:
            rows[0]["responses"][s] = rows[0]["parsed"][s] = None
    mutate_rows(directory / "process.jsonl", clear_stages)
    mutate_json(directory / "manifest.json", lambda m: m["summary"].update(
        statuses={"complete": 5, "format_error": 1, "request_error": 1}))
    result = runner.run(args(roots), client_factory=lambda **_: Client())
    assert result["cohort"]["N"] == 4 and result["cohort"]["D"] == 3
    skipped = read_jsonl(Path(result["run_root"]) / "evidence_all/statuses.jsonl")[0]
    assert skipped["status"] == "skipped_source_invalid"


@pytest.mark.parametrize("ratings", [
    [],
    [{"example_id": 1, "score": 4, "reason": "a"}],
    [{"example_id": 1, "score": 4, "reason": "a"}, {"example_id": 1, "score": 4, "reason": "a"}],
    [{"example_id": 99, "score": 4, "reason": "a"}, {"example_id": 2, "score": 4, "reason": "a"}],
    [{"example_id": 1, "score": True, "reason": "a"}, {"example_id": 2, "score": 4, "reason": "a"}],
    [{"example_id": 1, "score": 6, "reason": "a"}, {"example_id": 2, "score": 4, "reason": "a"}],
    [{"example_id": 1, "score": 4, "reason": ""}, {"example_id": 2, "score": 4, "reason": "a"}],
    [{"example_id": 1, "score": 4, "reason": "word " * 17}, {"example_id": 2, "score": 4, "reason": "a"}],
    [{"example_id": True, "score": 4, "reason": "a"}, {"example_id": 2, "score": 4, "reason": "a"}],
    [{"example_id": 2, "score": 4, "reason": "a"}, {"example_id": 1, "score": 4, "reason": "a"}],
    [{"example_id": 1, "score": 4}, {"example_id": 2, "score": 4, "reason": "a"}],
    [None, {"example_id": 2, "score": 4, "reason": "a"}],
])
def test_obsolete_or_misaligned_helpfulness_ratings_are_rejected(fixture, ratings):
    _, roots = fixture
    mutate_rows(roots["helpfulness"] / "process.jsonl", lambda rows: rows[0]["parsed"].update(
        stage2={"helpfulness": ratings}))
    with pytest.raises(ValueError, match="(?i)stage ?2"):
        sources.freeze_sources(roots["trf"], roots["helpfulness"])


@pytest.mark.parametrize("value", [None, [], {}, {"helpfulness": None}, {"helpfulness": [], "extra": True}])
def test_source_loader_rejects_invalid_saved_rating_structure(fixture, value):
    _, roots = fixture
    mutate_rows(roots["helpfulness"] / "process.jsonl", lambda rows: rows[0]["parsed"].update(stage2=value))
    with pytest.raises(ValueError, match="stage2"):
        sources.freeze_sources(roots["trf"], roots["helpfulness"])


def test_saved_ratings_reach_prompts_unchanged_on_run_and_resume(fixture):
    _, roots = fixture
    saved = {"helpfulness": [
        {"example_id": 1, "score": 5, "reason": "Same terminology."},
        {"example_id": 2, "score": 2, "reason": "Saved reason."},
    ]}
    mutate_rows(roots["helpfulness"] / "process.jsonl", lambda rows: rows[0]["parsed"].update(stage2=saved))
    client = Client({1: QwenRequestError("fixture failure", attempts=1, retriable=True)})
    result = runner.run(args(roots, "--variant", "evidence", "--scope", "all", "--limit", "1"),
                        client_factory=lambda **_: client)
    root = Path(result["run_root"])
    frozen = load_json(root / "input_snapshot.json")
    assert result["cohort"]["N"] == 1 and result["statuses"] == {"request_error": 1}
    assert frozen["records"][0]["helpfulness"]["parsed"]["stage2"] == saved
    stage4 = client.messages[0][-1]["content"]
    assert 'Helpfulness score: 5\nReason: "Same terminology."' in stage4
    assert 'Helpfulness score: 2\nReason: "Saved reason."' in stage4
    # Resume must use the frozen scores even after the source changes.
    mutate_rows(roots["helpfulness"] / "process.jsonl", lambda rows: rows[0]["parsed"].update(stage2=None))
    retry = Client()
    resumed = runner.run(runner.parse_args(["--run-id", "experiment", "--resume"]),
                         client_factory=lambda **_: retry)
    assert len(retry.messages) == 1 and retry.messages[0] == client.messages[0]
    assert resumed["statuses"] == {"complete": 1}
    assert resumed["logical_calls_all_attempts"] == 2
    assert load_json(root / "input_snapshot.json") == frozen


@pytest.mark.parametrize("branch,index,stage", [("trf", 5, "stage3"), ("helpfulness", 6, "stage2")])
def test_recorded_source_format_errors_are_not_reparsed(fixture, branch, index, stage):
    _, roots = fixture
    # Even a response that now looks parseable cannot override the recorded failure.
    def replace_raw(rows):
        if stage == "stage3":
            content = tagged("SQL .", [])
        else:
            content = json.dumps({"helpfulness": rows[0]["parsed"]["stage2"]["helpfulness"]})
        rows[index]["responses"][stage] = raw(content)
    mutate_rows(roots[branch] / "process.jsonl", replace_raw)
    frozen = sources.freeze_sources(roots["trf"], roots["helpfulness"])
    record = frozen["records"][index]
    assert not record["eligible"] and record[branch]["status"] == "format_error"
    assert record[branch]["prediction"] is None


def test_single_group_and_model_override(fixture):
    _, roots = fixture
    captured = {}
    client = Client()
    def factory(**kwargs):
        captured.update(kwargs)
        return client
    result = runner.run(args(roots, "--variant", "evidence", "--scope", "all", "--limit", "1",
                             "--model", "override-model", "--max-tokens", "2048"), client_factory=factory)
    assert list(result["groups"]) == ["evidence_all"]
    assert len(client.messages) == 1
    assert client.parameters[0]["max_tokens"] == 2048
    assert captured["settings"].chat_model == "override-model"
    assert captured["settings"].timeout_seconds == 120.
    assert captured["settings"].max_retries == 5


def test_prediction_span_order_is_not_disagreement(fixture):
    _, roots = fixture
    # Same offsets in reverse order in predictions should compare as the same set.
    trf_prediction = read_jsonl(roots["trf"] / "predictions.jsonl")[3]["prediction"]
    mutate_rows(roots["helpfulness"] / "predictions.jsonl", lambda rows: rows[3].update(
        prediction={**trf_prediction, "spans": list(reversed(trf_prediction["spans"]))}))
    frozen = sources.freeze_sources(roots["trf"], roots["helpfulness"])
    assert not frozen["records"][3]["disagrees"]


def test_all_skipped_requires_no_client_or_credentials(fixture, monkeypatch):
    _, roots = fixture
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("No scheduled calls"))
    result = runner.run(args(roots, "--limit", "1", "--scope", "disagree"))
    assert result["logical_calls_all_attempts"] == 0
    assert result["statuses"] == {"skipped_agreement": 2}


def test_interrupt_then_resume_pending_only(fixture):
    project, roots = fixture
    class Interrupted(Client):
        def chat(self, messages, **kwargs):
            if len(self.messages) == 1:
                raise KeyboardInterrupt()
            return super().chat(messages, **kwargs)
    with pytest.raises(KeyboardInterrupt):
        runner.run(args(roots), client_factory=lambda **_: Interrupted())
    directory = project / "output/trf_interaction/experiment"
    assert load_json(directory / "summary.json")["logical_calls_all_attempts"] == 1
    assert sum(len(read_jsonl(p)) for p in directory.glob("*/attempts.jsonl")) == 1
    retry = Client()
    result = runner.run(runner.parse_args(["--run-id", "experiment", "--resume"]),
                        client_factory=lambda **_: retry)
    assert len(retry.messages) == 33
    assert result["logical_calls_all_attempts"] == 16
    assert result["statuses"]["complete"] == 16


@pytest.mark.parametrize("changed_branch", ["trf", "helpfulness"])
def test_source_manifests_are_read_once_and_frozen(fixture, monkeypatch, changed_branch):
    _, roots = fixture
    real_load = load_json
    original = {branch: load_json(root / "manifest.json") for branch, root in roots.items()}
    manifest_reads = {root / "manifest.json": 0 for root in roots.values()}

    def racing_read(path):
        if path in manifest_reads:
            manifest_reads[path] += 1
            assert manifest_reads[path] == 1, "Source manifest must only be read once"
        value = real_load(path)
        if path == roots[changed_branch] / "manifest.json":
            changed = deepcopy(value)
            changed["run_id"] = "different-run"
            for field in ("inputs", "model", "generation", "retrieval"):
                changed["settings"][field] = {"changed": True}
            atomic_write_json(path, changed)
        return value

    monkeypatch.setattr("common.run_contract.load_json", racing_read)
    client = Client()
    result = runner.run(args(roots, "--variant", "evidence", "--scope", "all", "--limit", "1"),
                        client_factory=lambda **_: client)
    root = Path(result["run_root"])
    frozen = load_json(root / "input_snapshot.json")
    sources.validate_snapshot(frozen)
    assert all(count == 1 for count in manifest_reads.values())
    assert result["statuses"] == {"complete": 1}
    assert len(client.messages) == 1
    for branch in roots:
        assert frozen["sources"][branch]["manifest"] == original[branch]
    settings = load_json(root / "manifest.json")["settings"]
    assert settings["model"] == original["trf"]["settings"]["model"]
    assert settings["generation"] == original["trf"]["settings"]["generation"]


@pytest.mark.parametrize("field", ["schema_version", "parser_version", "future_field"])
def test_interaction_snapshot_rejects_unexpected_fields(fixture, field):
    _, roots = fixture
    frozen = sources.freeze_sources(roots["trf"], roots["helpfulness"])
    frozen[field] = "unsupported"
    with pytest.raises(ValueError, match="interaction snapshot fields"):
        sources.validate_snapshot(frozen)


def test_extra_conversation_turn_is_rejected(fixture):
    _, roots = fixture
    result = runner.run(args(roots), client_factory=lambda **_: Client())
    path = Path(result["run_root"]) / "evidence_all/prompts/records.json"
    mutate_json(path, lambda rows: rows[0]["messages"].append({"role": "user", "content": "new history"}))
    with pytest.raises(ValueError, match="Invalid conversation length"):
        runner.run(runner.parse_args(["--run-id", "experiment", "--resume"]))


@pytest.mark.parametrize("variant", ["self_reflection", "evidence"])
def test_preview_reads_changed_baseline_prompt(fixture, variant):
    _, roots = fixture
    mutate_json(roots["trf"] / "prompts/records.json",
                lambda rows: rows[0]["prompts"].update(stage1="foreign text"))
    result = runner.run(args(roots, "--variant", variant, "--scope", "all"), preview=True)
    record = load_json(Path(result["preview_root"]) / "input_snapshot.json")["records"][0]
    assert record["trf_history"][0]["content"].startswith("foreign text\n\n")


def test_evidence_commits_individually_and_publishes_in_batches(fixture, monkeypatch):
    _, roots = fixture
    writes, rendered, commits = [], [], []
    write, render, append = runner._write_group, runner.prompt_record, runner.append_jsonl

    def observe(*args):
        writes.append(len(commits))
        return write(*args)

    def prepare(row, group):
        rendered.append(row["idx"])
        return render(row, group)

    def persist(path, attempt):
        append(path, attempt)
        commits.append(attempt["idx"])
        assert [r["idx"] for r in read_jsonl(path)] == commits

    monkeypatch.setattr(runner, "_write_group", observe)
    monkeypatch.setattr(runner, "prompt_record", prepare)
    monkeypatch.setattr(runner, "append_jsonl", persist)
    result = runner.run(args(roots, "--variant", "evidence", "--scope", "all"),
                        client_factory=lambda **_: Client())
    assert len(commits) == result["logical_calls_all_attempts"] == 5
    assert sorted(rendered) == list(range(1, 8))
    assert writes == [0, len(commits)]


@pytest.mark.parametrize("tail", ["torn_json", "no_newline"])
def test_torn_tail_evidence_log_recovers_and_committed_corruption_fails(fixture, monkeypatch, tail):
    _, roots = fixture
    append = runner.append_jsonl

    def crash(path, attempt):
        if attempt["idx"] == 2:
            payload = (json.dumps(attempt).encode("utf-8")
                       if tail == "no_newline" else b'{"idx":2,"status":')
            with path.open("ab") as stream:
                stream.write(payload)
            raise OSError("simulated torn write")
        append(path, attempt)

    with monkeypatch.context() as patch_ctx:
        patch_ctx.setattr(runner, "append_jsonl", crash)
        with pytest.raises(OSError, match="simulated torn write"):
            runner.run(args(roots, "--variant", "evidence", "--scope", "all", "--limit", "3"),
                       client_factory=lambda **_: Client())

    resumed = runner.run(runner.parse_args(["--run-id", "experiment", "--resume"]),
                         client_factory=lambda **_: Client())
    assert resumed["statuses"] == {"complete": 3}
    log_path = Path(resumed["run_root"]) / "evidence_all/attempts.jsonl"
    assert log_path.read_bytes().endswith(b"\n")
    assert [r["idx"] for r in read_jsonl(log_path)] == [1, 2, 3]

    with log_path.open("ab") as stream:
        stream.write(b'{"corrupt":\n')
    with pytest.raises(ValueError):
        runner.run(runner.parse_args(["--run-id", "experiment", "--resume"]),
                   client_factory=lambda **_: Client())
