"""Exercise both real baseline entry points with shared, local test data."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier, Lock
from time import sleep

import pytest

from common.io_utils import atomic_write_json, atomic_write_jsonl, load_json, read_jsonl, sha256_file
from common.run_contract import baseline_prompts, bind_checkpoint
from demo_retrieval import core, snapshot
from helpfulness_inference import runner as helpfulness
from helpfulness_interaction import runner as h_runner, sampling_runner as h_sampling
from tests import test_trf_inference as fixture
from tests.run_fixtures import publish_decisions, publish_samples, trf_metadata
from tests.self_annotator.test_incremental_run import job
from trf_inference import runner as trf
from trf_interaction import runner as t_runner, sampling_runner as t_sampling
from trf_interaction.sources import freeze_sources


@pytest.fixture
def paired(tmp_path, monkeypatch):
    fixture.TrfRunTests().make_fixture(tmp_path)
    paths = {k: tmp_path / p for k, p in fixture.FIXTURE_PATHS.items()}
    rows = [{"idx": i, "sentence": s, "gold_spans": ["UNUSED_LABEL"]}
            for i, s in enumerate(["SQL and SQL", "No skill", "Unsolved", "Abstained"], 1)]
    source = paths["demo_input"]
    atomic_write_json(source, rows)
    fixture.write_pickle(paths["demo_embeddings"], {r["idx"]: [1., 0.] for r in rows})
    digest = sha256_file(source)
    decisions = [fixture.decision(i, r["sentence"], digest, status=status)
                 for i, (r, status) in enumerate(zip(rows, ("accepted", "negative", "unsolved", "abstained")), 1)]
    for row in decisions[2:]:
        row["has_skill"] = None
    decisions[0]["accepted_span_details"] = [
        {**decisions[0]["accepted_span_details"][0], "start": i, "end": i + 3, "text": "SQL"}
        for i in (8, 0)
    ]
    atomic_write_jsonl(paths["decisions"], decisions)
    publish_decisions(paths["decisions"])
    trf_metadata(paths["trf_input"], paths["trf_embeddings"], paths["decisions"])
    raw = {k: paths[k] for k in ("demo_input", "decisions", "demo_embeddings")}
    raw.update(query_input=source, query_embeddings=paths["demo_embeddings"])
    snap = tmp_path / "snapshot"
    snapshot.save_snapshot(snap, core.load_inputs(raw), sources=raw,
                           parameters=dict(neighbors=50, examples=16, ranking_rule="exact_votes"))
    calls, lock = [], Lock()
    for branch in (trf, helpfulness):
        monkeypatch.setattr(branch, "PROJECT_ROOT", tmp_path)
        monkeypatch.setattr(branch, "require_credentials", lambda *_: ("offline", "https://invalid.local"))

    def run(branch, *extra, name="base", fail=None):
        opts = ["--run-id", name, *extra]
        if "--resume" not in extra:
            opts += ["--test-set", str(source)]
            if branch is trf:
                opts += ["--trf-input", str(paths["trf_input"]), "--trf-embeddings", str(paths["trf_embeddings"])]
            if branch is helpfulness:
                opts += ["--retrieval-input", str(snap)]
            else:
                opts += ["--example-set", str(source), "--decisions", str(paths["decisions"])]

        class Client:
            def chat(self, messages, **kw):
                assert "UNUSED_LABEL" not in str(messages)
                first = messages[0]["content"]
                assert "identify possible Skill terms" not in first
                sentence = json.loads(first.split("Target sentence: ")[1].splitlines()[0])
                adjudication = first.startswith("Resolve the disagreement")
                stage = (len(messages) + 1) // 2 + int(not adjudication)
                with lock:
                    calls.append((branch, sentence, stage))
                if stage == 1:
                    assert sentence in ("Unsolved", "Abstained") and kw["max_tokens"] == 128
                    evidence = [json.loads(line.split(": ", 1)[1])
                                for line in first.splitlines() if line.startswith("Sample ")]
                    assert [s["has_skill"] for s in evidence] == [True, True, False, False, False]
                    assert evidence[0]["spans"][0]["text"] == sentence
                    assert "Example 1:" not in first
                    sleep(.03)
                    if fail == "hallucinated" and sentence == "Unsolved":
                        return {"content": '{"has_skill":true,"skills":["Invented"]}'}
                    if fail == "invalid" and sentence == "Unsolved":
                        return {"content": '{"has_skill":true,"skills":[]}'}
                    if fail == "request" and sentence == "Unsolved":
                        raise TimeoutError("offline")
                    value = {"has_skill": True, "skills": [sentence]}
                else:
                    skills = {"SQL and SQL": ["SQL", "SQL"], "No skill": []}.get(sentence, [sentence])
                    if adjudication:
                        annotation = json.loads(messages[1]["content"])
                    else:
                        assert len(messages) == (1 if stage == 2 else 3)
                        assert "preliminary Skill annotation from self-annotation consensus" in first
                        annotation = json.loads(first.split("Preliminary annotation: ")[1].splitlines()[0])
                        if sentence == "Abstained" and annotation["has_skill"] is False:
                            skills = []
                    assert annotation == {"has_skill": bool(skills), "skills": skills}
                    if stage == 2:
                        if fail == "later" and sentence == "Unsolved":
                            raise TimeoutError("offline")
                        count = 1 if sentence in ("SQL and SQL", "No skill") else 2
                        value = ({"trfs": []} if branch is trf else {"helpfulness": [
                            {"example_id": i + 1, "reason": "Example", "score": 3} for i in range(count)]})
                    else:
                        # Deliberately reverse a positive and negative initial assessment.
                        value = {"annotated_sentence": "<skill>No skill</skill>" if sentence == "No skill" else sentence}
                return {"content": json.dumps(value), "usage": {"total_tokens": 7}}

        result = branch.run(branch.parse_args(opts), client_factory=lambda **_: Client())
        return Path(result["run_root"]), result

    return run, calls


@pytest.mark.parametrize("first", [trf, helpfulness])
def test_one_adjudication_per_target_direct_and_snapshot(paired, first):
    run, calls = paired
    second = helpfulness if first is trf else trf
    a, original = run(first, "--workers", "2")
    b, reused = run(second)
    assert [r["successful_stage_calls"] for r in (original, reused)] == [7, 6]
    assert [r["usage_all_attempts"]["total_tokens"] for r in (original, reused)] == [49, 42]
    assert len(calls) == 13 and all(branch is first for branch, _, s in calls if s == 1)
    for path, expected in ((a, "adjudication"), (b, "shared_adjudication")):
        frozen = load_json(path / "prompts/records.json")
        assert all(x["idx"] != y["idx"] for x in frozen for y in x["retrieval"]["demonstrations"])
        process = read_jsonl(path / "process.jsonl")
        assert [r["responses"]["stage1"]["source"] for r in process[:3]] == [
            "self_annotation", "self_annotation", expected]
        assert not any(process[3]["responses"].values()) and process[3]["created_at"] is None
        predictions = read_jsonl(path / "predictions.jsonl")
        assert [r["prediction"]["has_skill"] for r in predictions[:3]] == [False, True, False]
        assert predictions[3]["prediction"] is None
        assert read_jsonl(path / "statuses.jsonl")[3]["status"] == "skipped_abstained"
        assert len(read_jsonl(path / "attempts.jsonl")) == 3
    frozen = freeze_sources(a, b) if first is trf else freeze_sources(b, a)
    assert [len(r["trf_history"]) for r in frozen["records"]] == [4, 4, 6, 0]
    for row in frozen["records"][:3]:
        assert row["trf"]["responses"]["stage1"]["content"] == row["helpfulness"]["responses"]["stage1"]["content"]
    run(first, "--resume")
    assert len(calls) == 13


def test_simultaneous_baselines_share_and_isolate_models(paired):
    from common.initial_assessment import SharedAdjudication
    from common.io_utils import sha256_json

    run, calls = paired
    sync = Barrier(2, timeout=10)

    def start(branch):
        sync.wait()
        return run(branch, "--workers", "2")

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(start, (trf, helpfulness)))
    for root, _ in results:
        manifest = load_json(root / "manifest.json")
        settings, provider = manifest["settings"], manifest["provider"]
        assert SharedAdjudication(root, manifest, {}).scope == sha256_json([
            "shared_stage1", provider["resolved"], provider.get("base_url"),
            settings["model"], settings["stage1_max_tokens"], settings["generation"]["temperature"],
        ])
    assert sum(r["successful_stage_calls"] for _, r in results) == len(calls) == 13
    assert sorted(q for _, q, s in calls if s == 1) == ["Unsolved"]
    _, other = run(trf, "--model", "other", name="other")
    assert other["successful_stage_calls"] == 7


@pytest.mark.parametrize("failure", ["invalid", "hallucinated", "request", "later"])
def test_failed_adjudication_is_not_shared_and_retry_reuses_first_valid_answer(paired, failure):
    run, calls = paired
    root, first = run(helpfulness, fail=failure)
    error = "format_error" if failure in ("invalid", "hallucinated") else "request_error"
    assert first["statuses"] == {"complete": 2, "skipped_abstained": 1, error: 1}
    assert read_jsonl(root / "statuses.jsonl")[2]["error"]["stage"] == ("stage2" if failure == "later" else "stage1")
    _, other = run(trf)
    assert other["successful_stage_calls"] == (6 if failure == "later" else 7)
    calls.clear()
    _, retry = run(helpfulness, "--resume")
    assert retry["statuses"] == {"complete": 3, "skipped_abstained": 1}
    assert calls == [(helpfulness, "Unsolved", i) for i in (2, 3)]


def test_modified_vote_in_prompt_cannot_trigger_a_new_adjudication(paired):
    run, calls = paired
    root, _ = run(trf, fail="request")
    snapshot = root / "prompts/records.json"
    rows = load_json(snapshot)
    task = rows[2]["prompts"]
    task["stage1"] = task["stage1"].replace("Sample 1:", "Sample 5:")
    atomic_write_json(snapshot, rows)
    calls.clear()
    with pytest.raises(ValueError, match="Stage 1 evidence"):
        run(trf, "--resume")
    assert not calls


def test_replay_rejects_modified_initial_answer_even_with_rebound_checkpoint(paired):
    run, calls = paired
    root, _ = run(trf)
    log = root / "attempts.jsonl"
    rows = read_jsonl(log)
    rows[0]["responses"]["stage1"]["content"] = '{"has_skill":false,"skills":[]}'
    rows[0].pop("checkpoint_sha256")
    rows[0] = bind_checkpoint(rows[0], load_json(root / "manifest.json")["config_sha256"])
    atomic_write_jsonl(log, rows)
    calls.clear()
    with pytest.raises(ValueError, match="Stage 1 differs"):
        run(trf, "--resume")
    assert not calls


def repaired_publication(tmp_path, status, valid, *, separate=False, sentence="Abstained"):
    original = tmp_path / fixture.FIXTURE_PATHS["decisions"]
    rows = read_jsonl(original)
    path = tmp_path / "repair/selected/decisions.jsonl" if separate else original
    rows[-1] = fixture.decision(4, sentence, rows[0]["source_sha256"], status=status)
    if separate:
        rows = rows[-1:]
    atomic_write_jsonl(path, rows)
    publish_decisions(path, parsed_sha256=publish_samples(path, rows, {4: valid}))
    return path


@pytest.mark.parametrize("status", ["accepted", "negative", "unsolved"])
@pytest.mark.parametrize("separate", [False, True])
def test_resume_releases_only_five_valid_positions_and_preserves_complete_rows(paired, tmp_path, status, separate):
    run, calls = paired
    starts = {branch: run(branch)[0] for branch in (trf, helpfulness)}
    old = {branch: (root / "attempts.jsonl").read_bytes() for branch, root in starts.items()}
    calls.clear()
    repair = repaired_publication(tmp_path, "accepted", 4, separate=separate)
    flags = ["--query-decisions", str(repair)] if separate else []
    for branch in starts:
        _, waiting = run(branch, "--resume", *flags)
        assert waiting["statuses"] == {"complete": 3, "skipped_abstained": 1}
    assert calls == []
    repaired_publication(tmp_path, status, 5, separate=separate)
    for branch, root in starts.items():
        _, done = run(branch, "--resume", *flags)
        assert done["statuses"] == {"complete": 4} and done["attempt_records"] == 4
        assert (root / "attempts.jsonl").read_bytes().startswith(old[branch])
        manifest = load_json(root / "manifest.json")
        assert list(manifest["query_updates"]) == ["4"]
        update = manifest["query_updates"]["4"]
        assert set(update) == {"idx", "sentence", "decision", "stage1", "valid_votes",
                               "origin", "source", "checkpoint_sha256"}
        assert update["origin"] == {"run_id": repair.parent.parent.name, "dataset_id": "fixture"}
        assert update["source"] == str(repair.resolve()) and update["valid_votes"] == 5
        applied = baseline_prompts(root, manifest)[3]
        assert applied["query_decision"]["status"] == status
        assert applied["prompts"]["stage1"] == read_jsonl(root / "prompts.jsonl")[3]["prompts"]["stage1"]
        initial = read_jsonl(root / "process.jsonl")[3]["responses"]["stage1"]
        assert initial["decision_status"] == status
        if status != "unsolved":
            assert json.loads(initial["content"])["has_skill"] == (status == "accepted")
    assert all(q == "Abstained" for _, q, _ in calls)
    assert [stage for _, _, stage in calls] == ([1] if status == "unsolved" else []) + [2, 3, 2, 3]
    calls.clear()
    for branch in starts:
        run(branch, "--resume")
    assert calls == []
    assert all(row["eligible"] for row in freeze_sources(*starts.values())["records"])


def test_bad_repair_source_or_corrupt_amendment_cannot_reopen_other_queries(paired, tmp_path):
    run, calls = paired
    root, _ = run(trf)
    calls.clear()
    path = repaired_publication(tmp_path, "negative", 5, separate=True, sentence="Different")
    with pytest.raises(ValueError, match="sentence differs"):
        run(trf, "--resume", "--query-decisions", str(path))
    path = repaired_publication(tmp_path, "negative", 5, separate=True)
    parsed = path.parent.parent / "parsed/samples.jsonl"
    parsed.write_bytes(parsed.read_bytes() + b" ")
    with pytest.raises(ValueError, match="samples.jsonl"):
        run(trf, "--resume", "--query-decisions", str(path))
    assert not calls
    repaired_publication(tmp_path, "negative", 5, separate=True)
    run(trf, "--resume", "--query-decisions", str(path))
    manifest = load_json(root / "manifest.json")
    manifest["query_updates"]["4"]["decision"]["status"] = "accepted"
    atomic_write_json(root / "manifest.json", manifest)
    calls.clear()
    with pytest.raises(ValueError, match="checkpoint identity"):
        run(trf, "--resume")
    assert not calls


def test_real_annotation_retries_unblock_all_skipped_run_without_premature_credentials(
        job, paired, tmp_path, monkeypatch):
    annotate, root, client = job
    run, calls = paired
    source = tmp_path / "one_target.json"
    atomic_write_json(source, [{"idx": 1, "sentence": "SQL and SQL"}])
    client.fail = {1, 2, 3, 8}
    annotate(source=source)
    decisions = root / "selected/decisions.jsonl"
    assert read_jsonl(decisions)[0]["status"] == "abstained"
    with monkeypatch.context() as block:
        for branch in (trf, helpfulness):
            block.setattr(branch, "require_credentials", lambda *_: pytest.fail("No eligible targets"))
            base, summary = run(branch, "--limit", "1", "--query-decisions", str(decisions))
            assert summary["statuses"] == {"skipped_abstained": 1}
            assert summary["successful_stage_calls"] == summary["attempt_records"] == 0
            assert not (base / "attempts.jsonl").exists()
            runner, sampling = (t_runner, t_sampling) if branch is trf else (h_runner, h_sampling)
            block.setattr(runner, "PROJECT_ROOT", tmp_path)
            block.setattr(sampling, "require_credentials", branch.require_credentials)
            flag = "--trf-run" if branch is trf else "--helpfulness-run"
            batch = runner.run(runner.parse_args(["--variant", "multi_sample", "--run-id", "empty", flag, str(base)]))
            assert batch["status"] == "completed" and batch["summary"]["selected_count"] == 0
            assert batch["summary"]["prediction_coverage"] is None
            assert not read_jsonl(Path(batch["run_root"]) / "multi_sample_all/checkpoints.jsonl")
        annotate("--resume", source=source)
        row, = read_jsonl(decisions)
        assert row["status"] == "accepted" and row["existence_consensus"]["valid_votes"] == 4
        for branch in (trf, helpfulness):
            _, summary = run(branch, "--resume")
            assert summary["statuses"] == {"skipped_abstained": 1}
    assert not calls
    annotate("--resume", source=source)
    assert len(client.calls) == 9
    for branch in (trf, helpfulness):
        _, summary = run(branch, "--resume")
        assert summary["statuses"] == {"complete": 1} and summary["successful_stage_calls"] == 2
    assert [stage for _, _, stage in calls] == [2, 3, 2, 3]


@pytest.mark.parametrize("branch,name,interaction", [
    (trf, "trf", t_runner), (helpfulness, "helpfulness", h_runner),
])
@pytest.mark.parametrize("damage,error", [
    ("missing_tokens", "stage1_max_tokens"), ("wrong_schema", "prompt_schema"),
    ("missing_origin", "self-annotation source"), ("missing_retrieval", "inference settings.*retrieval"),
    ("span_v2", "unsupported retrieval"), ("ranking_version", "unsupported retrieval"),
    ("consensus_schema", "self-annotation source"),
])
def test_all_consumers_reject_obsolete_baselines_before_requests(
    paired, tmp_path, monkeypatch, branch, name, interaction, damage, error,
):
    from bidirectional_interaction.sources import freeze_sources as bidirectional
    from common.run_contract import checkpoint_identity
    from fusion_agent.sources import freeze_sources as fusion

    run, calls = paired
    a, _ = run(trf)
    b, _ = run(helpfulness)
    root = a if branch is trf else b
    manifest = load_json(root / "manifest.json")
    settings = manifest["settings"]
    if damage == "missing_tokens":
        settings.pop("stage1_max_tokens")
    elif damage == "wrong_schema":
        settings["prompt_schema"] = "blind-v1"
    elif damage == "missing_origin":
        settings["upstream"].pop("query_annotation")
    elif damage == "missing_retrieval":
        settings.pop("retrieval")
    elif damage == "ranking_version":
        settings["retrieval"][damage] = "skill-trf-ranking-v2"
    elif damage == "consensus_schema":
        settings["upstream"]["annotation"][damage] = "skill-span-exact-first-v2"
    else:
        settings["retrieval"]["ranking_rule"] = "span_f1"  # Still carries the exact-vote ordering.
    manifest["config_sha256"] = checkpoint_identity(manifest)
    atomic_write_json(root / "manifest.json", manifest)
    config = tmp_path / "sources.json"
    atomic_write_json(config, {"trf": str(a), "helpfulness": str(b)})
    monkeypatch.setattr(interaction, "PROJECT_ROOT", tmp_path)
    calls.clear()
    with pytest.raises(ValueError, match=error):
        run(branch, "--resume")
    for variant in ("multi_sample", "self_reflection"):
        opts = ["--variant", variant, "--run-id", "blocked", f"--{name}-run", str(root)]
        with pytest.raises(ValueError, match=error):
            interaction.run(interaction.parse_args(opts), preview=True)
    for freeze, args in ((freeze_sources, (a, b)), (bidirectional, (a, b)), (fusion, (tmp_path, config))):
        with pytest.raises(ValueError, match=error):
            freeze(*args)
    assert not calls
    assert not (tmp_path / f"output/{name}_interaction/.previews/blocked").exists()


def test_downstream_history_preserves_consensus_without_a_fake_assistant_reply(paired):
    from bidirectional_interaction.sources import freeze_sources as bidirectional
    from common.sampling_lifecycle import sampling_inputs
    from trf_interaction.reflection import ReflectionState, freeze_prompts
    from helpfulness_interaction.reflection import ReflectionState as HelpfulState
    from helpfulness_interaction.reflection_runner import source_records

    run, _ = paired
    a, _ = run(trf)
    b, _ = run(helpfulness)
    snapshot, *_ = bidirectional(a, b)
    assert [len(r["branches"]["helpfulness"]["prefix"]) for r in snapshot["records"]] == [4, 4, 6, 0]
    rows = freeze_sources(a, b)["records"]
    freeze_prompts(rows, 1, ["self_reflection_all"])
    helpful_rows = source_records(b, None, 1, load_json(b / "manifest.json"))
    for i, terms in enumerate((["SQL", "SQL"], [], ["Unsolved"])):
        initial = json.dumps({"has_skill": bool(terms), "skills": terms})
        for state in (ReflectionState(rows[i], "self_reflection_all", 1), HelpfulState(helpful_rows[i], 1)):
            prompt = state.next_prompt()
            assert prompt["stage"] == "stage2"
            prefix, workspace, task = prompt["messages"]
            assert "Preliminary annotation: " + initial in prefix["content"]
            assert "Sample 1:" not in prefix["content"]
            assert [line.split(":")[0] for line in workspace["content"].splitlines()] == ["stage2", "stage3"]
            assert "Stage 1" not in task["content"]
    for root in (a, b):
        samples = list(sampling_inputs(root, load_json(root / "manifest.json")))
        assert [r["idx"] for r, _ in samples] == [1, 2, 3]
        for record, saved in samples:
            assert record["prompts"] == saved["prompts"]
            assert record["query_decision"] == saved["query_decision"]


@pytest.mark.parametrize("temperature", [None, "0"])
def test_five_baseline_chats_use_the_same_adjudication_rules(paired, tmp_path, monkeypatch, temperature):
    from collections import Counter
    from common.inference_conversation import baseline_history

    run, _ = paired
    for name, baseline, runner, sampling in (
        ("trf", trf, t_runner, t_sampling), ("helpfulness", helpfulness, h_runner, h_sampling),
    ):
        root, _ = run(baseline)
        monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)
        monkeypatch.setattr(sampling, "require_credentials", baseline.require_credentials)
        chats = {}
        for prompt, process in zip(baseline_prompts(root, load_json(root / "manifest.json")),
                                   read_jsonl(root / "process.jsonl")):
            if prompt["query_decision"]["status"] != "abstained":
                chats[prompt["sentence"]] = baseline_history(prompt["prompts"], process["responses"])
        calls = []

        class Client:
            def chat(self, messages, **kw):
                sentence = json.loads(messages[0]["content"].split("Target sentence: ")[1].splitlines()[0])
                chat = chats[sentence]
                assert messages == chat[:len(messages)]
                assert kw["temperature"] == (0.7 if temperature is None else 0.0)
                stage = 3 - (len(chat) - len(messages) - 1) // 2
                calls.append((sentence, stage))
                if stage == 1:
                    assert kw["max_tokens"] == 128 and sentence == "Unsolved"
                return {"content": chat[len(messages)]["content"]}

        options = ["--variant", "multi_sample", "--run-id", "samples", f"--{name}-run", str(root),
                   "--workers", "4"]
        if temperature is not None:
            options += ["--temperature", temperature]
        result = runner.run(runner.parse_args(options), client_factory=lambda **_: Client())
        assert not result["has_errors"]
        expected = Counter({(sentence, stage): 5 for sentence in chats for stage in (2, 3)})
        # The default sampling temperature differs from the baseline. The first branch
        # shares the fresh adjudication across all workers and the other branch.
        if name == "trf" and temperature is None:
            expected["Unsolved", 1] = 1
        assert Counter(calls) == expected
        assert len(read_jsonl(Path(result["run_root"]) / "multi_sample_all/checkpoints.jsonl")) == 15
