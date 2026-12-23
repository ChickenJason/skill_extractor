"""Exercise the public annotation runner with local files and no network."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Barrier, Event, get_ident
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from common import io_utils
from self_annotator.config import load_config
from common.qwen_client import QwenRequestError
from self_annotator import ask_qwen, consensus, generate_prompts, parse_answers, runner, selection
from self_annotator.validator import validate
from self_annotator.records import ARTIFACTS, annotation_source


class Client:
    def __init__(self):
        self.calls = []
        self.fail = set()

    def chat(self, messages, **kwargs):
        sentence = json.loads(messages[0]["content"])
        self.calls.append(sentence)
        if len(self.calls) in self.fail:
            raise QwenRequestError("interrupted", attempts=1, retriable=False)
        tagged = sentence.replace("SQL", "<skill>SQL</skill>")
        return {"content": json.dumps({"annotated_sentence": tagged}), "usage": {"total_tokens": 3}}


@pytest.fixture
def job(tmp_path, monkeypatch):
    config = load_config(ROOT / "config/self_annotator_qwen.json")
    config["output"]["runs_root"] = str(tmp_path / "runs")
    config["prompt"]["template"] = str(tmp_path / "template.txt")
    (tmp_path / "template.txt").write_text("<sentence_json>", encoding="utf-8")
    io_utils.atomic_write_json(tmp_path / "source.json", [
        {"idx": 3, "sentence": "Use SQL."}, {"idx": 1, "sentence": "Write SQL."},
        {"idx": 2, "sentence": "No skill."},
    ])
    path = tmp_path / "config.json"
    io_utils.atomic_write_json(path, config)
    client = Client()

    def factory(*, api_key, settings, **kwargs):
        client.settings = settings
        return client

    monkeypatch.setattr(ask_qwen, "QwenClient", factory)
    monkeypatch.setattr(ask_qwen, "require_credentials", Mock(return_value=("fake", "https://example.invalid")))

    def run(*extra, run_id="trial", source=tmp_path / "source.json"):
        return runner.run(runner.parse_args([
            "--config", str(path), "--run-id", run_id, "--input", str(source), *extra,
        ]))

    return run, tmp_path / "runs/trial", client


def spy(monkeypatch, module, name):
    wrapped = Mock(wraps=getattr(module, name))
    monkeypatch.setattr(module, name, wrapped)
    return wrapped


@pytest.mark.parametrize("mode", [[], ["--resume"], ["--validate-only"]])
@pytest.mark.parametrize("source", [[], ["--input", "   "]])
def test_annotation_requires_explicit_input(mode, source, capsys):
    with pytest.raises(SystemExit) as exc:
        runner.parse_args(["--run-id", "trial", *mode, *source])
    assert exc.value.code == 2 and "--input" in capsys.readouterr().err


def test_missing_input_file_fails_before_run_setup(job, tmp_path):
    run, root, client = job
    with pytest.raises(FileNotFoundError, match="--input"):
        run(source=tmp_path / "missing.json")
    assert not root.exists() and not client.calls and not ask_qwen.require_credentials.called


def test_prepare_once_and_completed_resume_is_read_only(job, tmp_path, monkeypatch):
    run, root, client = job
    validate_id = spy(monkeypatch, io_utils, "validate_run_id")
    schema = spy(monkeypatch, ask_qwen, "annotation_response_schema")
    load_raw = spy(monkeypatch, ask_qwen, "load_latest_query_records")
    result = run()
    assert len(client.calls) == 15 and result["records"] == 3
    assert schema.call_count == validate_id.call_count == ask_qwen.require_credentials.call_count == 1
    assert load_raw.call_count == 0
    assert list(root.rglob("summary.json")) == [root / "selected/summary.json"]
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    renamed = (tmp_path / "template.txt").rename(tmp_path / "renamed.txt")
    config = io_utils.load_json(tmp_path / "config.json")
    config["prompt"]["template"] = str(renamed)
    io_utils.atomic_write_json(tmp_path / "config.json", config)
    for mod, name in [(runner, "validate_records"),
                      (parse_answers, "parse_raw_records"), (consensus, "aggregate_records"),
                      (selection, "select_annotations"), (runner, "validate_outputs")]:
        monkeypatch.setattr(mod, name, lambda *a, **kw: pytest.fail("unexpected replay"))
    assert run("--resume") == result
    assert schema.call_count == validate_id.call_count == 2
    assert load_raw.call_count == 0 and ask_qwen.require_credentials.call_count == 1
    assert before == {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    renamed.write_text("Changed <sentence_json>", encoding="utf-8")
    assert run("--resume") == result
    assert len(client.calls) == 15
    assert before == {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


def test_resume_ignores_legacy_summary_stamps_without_rewriting_files(job):
    run, root, client = job
    result = run()
    manifest = io_utils.load_json(root / "manifest.json")
    stamps = manifest["postprocessing"]["files"]
    for stage in ("raw", "parsed", "aggregated"):
        name = f"{stage}/summary.json"
        assert name not in stamps
        stamps[name] = [2, 1]
    # Keep one old report and leave the other two missing.
    (root / "raw/summary.json").write_bytes(b"{}")
    io_utils.atomic_write_json(root / "manifest.json", manifest)
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    assert run("--resume") == result
    assert len(client.calls) == 15
    assert before == {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


def test_resume_and_reaggregate_use_saved_records_without_prompt_comparison(job, tmp_path, monkeypatch):
    from self_annotator.reaggregate import reaggregate_run

    run, root, client = job
    client.fail = {6}
    run()
    manifest = io_utils.load_json(root / "manifest.json")
    assert {"template_sha256", "prompts_sha256"}.isdisjoint(manifest)
    assert {"template_sha256", "prompt_input_sha256"}.isdisjoint(manifest["settings"])
    (tmp_path / "template.txt").unlink()
    monkeypatch.setattr(generate_prompts, "render_prompt", lambda *_: pytest.fail("unexpected render"))
    snapshot = root / "prompts/records.json"
    rows = io_utils.load_json(snapshot)
    rows[0]["prompt"] = "Updated prompt for a completed sentence"
    rows[1]["prompt"] = "  " + rows[1]["prompt"]
    io_utils.atomic_write_json(snapshot, rows)
    assert run("--resume")["records"] == 3
    assert client.calls[15:] == ["Write SQL."] * 5
    attempts = io_utils.read_jsonl(root / "raw/responses.jsonl")
    assert attempts[0]["prompt"] != rows[0]["prompt"]
    assert attempts[-1]["prompt"] == rows[1]["prompt"]
    derived = reaggregate_run(
        source_root=root, run_id="replay", config=io_utils.load_json(tmp_path / "config.json")
    )
    assert derived["status"] == "completed" and len(client.calls) == 20
    assert {"template_sha256", "prompts_sha256"}.isdisjoint(derived)


def test_resume_retires_old_prompt_metadata_on_next_write(job, tmp_path):
    run, root, client = job
    client.fail = {6}
    run()
    path = root / "manifest.json"
    manifest = io_utils.load_json(path)
    settings = manifest["settings"]
    manifest["template_sha256"] = settings["template_sha256"] = "a" * 64
    manifest["prompts_sha256"] = settings["prompt_input_sha256"] = "b" * 64
    manifest["config_sha256"] = ask_qwen.checkpoint_identity(
        manifest, settings_override=ask_qwen._comparable_settings(settings)
    )
    io_utils.atomic_write_json(path, manifest)
    (tmp_path / "template.txt").write_text("Changed <sentence_json>", encoding="utf-8")
    result = run("--resume")
    updated = io_utils.load_json(path)
    assert {"template_sha256", "prompts_sha256"}.isdisjoint(updated)
    assert {"template_sha256", "prompt_input_sha256"}.isdisjoint(updated["settings"])
    assert run("--resume") == result
    assert len(client.calls) == 20


def test_resume_still_checks_sentence_identity(job):
    run, root, client = job
    run()
    path = root / "prompts/records.json"
    rows = io_utils.load_json(path)
    rows[0]["sentence"] = "Different sentence."
    io_utils.atomic_write_json(path, rows)
    with pytest.raises(ValueError, match="Source sentences"):
        run("--resume")
    assert len(client.calls) == 15


def test_offline_stages_require_current_config(job, tmp_path):
    run, root, _ = job
    run()
    path = tmp_path / "config.json"
    validate(path, root.name)
    config = io_utils.load_json(path)
    config["config_version"] = "retired"
    io_utils.atomic_write_json(path, config)
    with pytest.raises(ValueError, match="Unexpected config"):
        validate(path, root.name)


def test_resume_and_offline_reaggregation_use_latest_valid_count(job, tmp_path):
    from self_annotator.reaggregate import reaggregate_run
    run, root, client = job
    client.fail = {11, 12, 16}
    chat = client.chat

    def chat_with_parse_failure(*args, **kwargs):
        response = chat(*args, **kwargs)
        if len(client.calls) == 17:
            response["content"] = "not JSON"
        return response

    client.chat = chat_with_parse_failure

    def votes(directory):
        rows = io_utils.read_jsonl(directory / "selected/decisions.jsonl")
        row = next(row for row in rows if row["idx"] == 2)
        formal = io_utils.load_json(directory / "selected/annotations.json")
        assert any(r["idx"] == 2 for r in formal) == (row["status"] == "negative")
        counts = row["existence_consensus"]
        assert "successful_requests" not in counts
        audits = io_utils.read_jsonl(directory / "aggregated/aggregation_audit.jsonl")
        thresholds = next(r["vote_thresholds"] for r in audits if r["idx"] == row["idx"])
        return counts["valid_votes"], thresholds["min_no_skill_votes"], counts["no_skill_votes"], row["status"]

    run()
    assert votes(root) == (3, 2.4, 3, "negative")
    reaggregate_run(source_root=root, run_id="regroup", config=io_utils.load_json(tmp_path / "config.json"))
    assert votes(root.parent / "regroup") == (3, 2.4, 3, "negative")
    assert len(client.calls) == 15

    run("--resume")
    assert votes(root) == (3, 2.4, 3, "negative")
    reaggregate_run(source_root=root, run_id="mixed", config=io_utils.load_json(tmp_path / "config.json"))
    assert votes(root.parent / "mixed") == votes(root)
    run("--resume")
    assert votes(root) == (5, 4.0, 5, "negative")
    assert client.calls[15:] == ["No skill."] * 10
    run("--resume")
    assert len(client.calls) == 25


def test_resume_revotes_legacy_cache_without_resampling_or_reparsing(job, monkeypatch):
    run, root, client = job
    chat = client.chat

    def two_parse_errors(*args, **kwargs):
        response = chat(*args, **kwargs)
        if len(client.calls) in (11, 12):
            response["content"] = "not JSON"
        return response

    client.chat = two_parse_errors
    # Reproduce a publication that used all five successful requests as the basis.
    thresholds = consensus._valid_vote_thresholds
    with monkeypatch.context() as old:
        old.setattr(consensus, "_valid_vote_thresholds", lambda config, count: thresholds(config, 5))
        assert run()["formal"] == 2
    path = root / "manifest.json"
    manifest = io_utils.load_json(path)
    manifest["postprocessing"].pop("vote_basis")
    io_utils.atomic_write_json(path, manifest)
    parse = spy(monkeypatch, parse_answers, "parse_raw_records")
    aggregate = spy(monkeypatch, consensus, "aggregate_records")
    assert run("--resume")["formal"] == 3
    assert io_utils.load_json(path)["postprocessing"]["vote_basis"] == "valid_votes"
    assert run("--resume")["formal"] == 3
    assert len(client.calls) == 15
    parse.assert_not_called()
    aggregate.assert_called_once()


def test_resume_refreshes_legacy_aggregation_without_sampling_or_parsing(job, monkeypatch):
    run, root, client = job
    run()
    path = root / "manifest.json"
    manifest = io_utils.load_json(path)
    manifest["postprocessing"].pop("aggregation_output_version")
    io_utils.atomic_write_json(path, manifest)
    parse = spy(monkeypatch, parse_answers, "parse_raw_records")
    aggregate = spy(monkeypatch, consensus, "aggregate_records")
    select = spy(monkeypatch, selection, "select_annotations")
    result = run("--resume")
    assert run("--resume") == result
    assert len(client.calls) == 15
    parse.assert_not_called()
    aggregate.assert_called_once()
    select.assert_called_once()
    assert io_utils.load_json(path)["postprocessing"]["aggregation_output_version"] == consensus.AGGREGATION_OUTPUT_VERSION


def test_published_audits_join_by_idx_and_preserve_span_scores(job, tmp_path):
    from demo_retrieval.ranking import load_span_scores, score_span_sets

    run, root, _ = job
    run()
    decisions = {r["idx"]: r for r in io_utils.read_jsonl(root / "selected/decisions.jsonl")}
    audits = io_utils.read_jsonl(root / "aggregated/uncertainty_audit.jsonl")
    path = tmp_path / "reordered.jsonl"
    io_utils.atomic_write_jsonl(path, audits[::-1])
    for rule in ("span_f1", "span_jaccard"):
        scores = load_span_scores(path, decisions, rule)
        assert {idx: row["score"] for idx, row in scores.items()} == {1: 1, 2: 1, 3: 1}
    decision = decisions[1]
    audit = next(row for row in audits if row["idx"] == 1)
    with pytest.raises(ValueError, match="does not match"):
        score_span_sets(decision, {**audit, "idx": 3}, "span_f1")
    for key in ("status", "sentence"):
        with pytest.raises(ValueError, match="does not match"):
            score_span_sets(decision, {**audit, key: "wrong"}, "span_f1")
    detail = decision["accepted_span_details"][0]
    for change in ({"sample_indexes": [1, 2, 3, 4]}, {"exact_votes": 4}):
        updated = {**decision, "accepted_span_details": [{**detail, **change}]}
        for rule in ("span_f1", "span_jaccard"):
            assert score_span_sets(updated, audit, rule) == score_span_sets(decision, audit, rule)


def test_resume_refreshes_old_parsed_cache_without_resampling_complete_inputs(job):
    run, root, client = job
    run()
    path = root / "manifest.json"
    manifest = io_utils.load_json(path)
    manifest["postprocessing"]["parser_version"] = "inline-parser-v5.0"
    io_utils.atomic_write_json(path, manifest)
    run("--resume")
    assert len(client.calls) == 15
    assert io_utils.load_json(path)["postprocessing"]["parser_version"] == parse_answers.PARSER_VERSION
    assert all(row["request_status"] == "ok" for row in io_utils.read_jsonl(root / "parsed/samples.jsonl"))


def test_only_retry_changed_sentence_and_merge_sorted_outputs(job, monkeypatch):
    run, root, client = job
    client.fail = {6, 7, 8}
    assert run()["formal"] == 2
    before = io_utils.read_jsonl(root / "selected/decisions.jsonl")
    assert before[0]["status"] == "abstained"
    raw = spy(monkeypatch, ask_qwen, "load_latest_query_records")
    parse = spy(monkeypatch, parse_answers, "parse_response_content_detailed")
    aggregate = spy(monkeypatch, consensus, "aggregate_sentence")
    select = spy(monkeypatch, selection, "select_annotations")
    digest = spy(monkeypatch, runner, "sha256_json")
    result = run("--resume")
    assert digest.call_count == 1
    assert result["formal"] == 3
    assert client.calls[15:] == ["Write SQL."] * 5
    assert raw.call_count == aggregate.call_count == select.call_count == 1
    assert parse.call_count == 5
    assert [row["idx"] for row in select.call_args.args[0]] == [1]
    decisions = io_utils.read_jsonl(root / "selected/decisions.jsonl")
    assert [r["idx"] for r in decisions] == [1, 2, 3]
    assert decisions[1:] == before[1:]
    assert decisions[0]["status"] == "accepted"
    assert io_utils.load_json(root / "manifest.json")["summary"]["total_tokens"] == 45
    assert list(root.rglob("summary.json")) == [root / "selected/summary.json"]
    assert len(io_utils.read_jsonl(root / "raw/responses.jsonl")) == 4
    rows, _ = ask_qwen.load_latest_query_records(root / "raw/responses.jsonl",
                                                 io_utils.load_json(root / "manifest.json"),
                                                 io_utils.load_json(root / "prompts/records.json"))
    latest = [rows[idx] for idx in sorted(rows)]
    parsed = parse_answers.parse_raw_records(latest)
    assert io_utils.read_jsonl(root / "parsed/samples.jsonl") == parsed
    cfg = io_utils.load_json(root / "manifest.json")["settings"]["aggregation"]
    for name, rows in zip(("consensus", "aggregation_audit", "uncertainty_audit"),
                          consensus.aggregate_records(parsed, cfg)):
        assert io_utils.read_jsonl(root / f"aggregated/{name}.jsonl") == rows


@pytest.mark.parametrize("target, counts", [
    ("parsed/samples.jsonl", (15, 0, 0)),
    ("selected/summary.json", (0, 0, 0)),
    ("aggregated/consensus.jsonl", (0, 3, 0)), ("aggregated/uncertainty_audit.jsonl", (0, 3, 0)),
    ("selected/annotations.json", (0, 0, 1)), ("selected/decisions.jsonl", (0, 0, 1)),
])
def test_missing_output_only_recomputes_affected_stage(job, monkeypatch, target, counts):
    run, root, client = job
    result = run()
    path = root / target
    original = path.read_bytes()
    path.unlink()
    calls = [spy(monkeypatch, mod, name) for mod, name in (
        (parse_answers, "parse_response_content_detailed"), (consensus, "aggregate_sentence"),
        (selection, "select_annotations"),
    )]
    assert run("--resume") == result
    assert tuple(fn.call_count for fn in calls) == counts
    assert len(client.calls) == 15
    assert ask_qwen.require_credentials.call_count == 1
    if target.endswith("/summary.json"):
        actual, expected = io_utils.load_json(path), json.loads(original)
        actual.pop("updated_at")
        expected.pop("updated_at")
        assert actual == expected
    else:
        assert path.read_bytes() == original


def test_completed_resume_accepts_reformatted_snapshot_but_rejects_changed_input(job, tmp_path):
    run, root, client = job
    result = run()
    before = (root / "manifest.json").read_bytes()
    snapshot = root / "prompts/records.json"
    snapshot.write_bytes(snapshot.read_bytes() + b" ")
    assert run("--resume") == result
    source = tmp_path / "source.json"
    source.write_bytes(source.read_bytes() + b" ")
    with pytest.raises(ValueError, match="does not match"):
        run("--resume")
    assert (root / "manifest.json").read_bytes() == before
    assert len(client.calls) == 15


def test_fail_fast_reuses_already_committed_queries(job):
    run, root, client = job
    client.fail = {7}
    with pytest.raises(RuntimeError, match="sampling failed"):
        run("--fail-fast")
    assert len(client.calls) == 10
    assert run("--resume")["records"] == 3
    assert len(client.calls) == 20
    assert client.calls.count("Use SQL.") == 5
    assert io_utils.load_json(root / "manifest.json")["status"] == "completed"


def test_sentence_workers_overlap_and_publish_serial_equivalent_results(job, monkeypatch):
    run, root, serial = job
    caller = get_ident()
    clients = []
    started = Barrier(2, timeout=5)
    third_saved = Event()

    class WorkerClient(Client):
        def __init__(self, *, settings, **kwargs):
            super().__init__()
            self.settings = settings
            self.owner = get_ident()
            self.closed = False
            clients.append(self)

        def chat(self, messages, **kwargs):
            assert get_ident() == self.owner != caller and not self.closed
            if not self.calls:
                started.wait()
                # Hold the second sentence until the first worker finishes two.
                if json.loads(messages[0]["content"]) == "Write SQL.":
                    assert third_saved.wait(5)
            return {**super().chat(messages, **kwargs), "latency_ms": 17, "attempts": 2}

        def close(self):
            self.closed = True

    def save(path, record):
        assert get_ident() == caller
        io_utils.append_jsonl(path, record)
        if record["idx"] == 2:
            third_saved.set()

    with monkeypatch.context() as patch:
        patch.setattr(ask_qwen, "QwenClient", WorkerClient)
        patch.setattr(ask_qwen, "append_jsonl", save)
        result = run("--workers", "2")

    assert len(clients) == len({c.owner for c in clients}) == 2
    assert all(c.closed for c in clients)
    assert sorted(c.calls for c in clients) == [
        ["Use SQL."] * 5 + ["No skill."] * 5, ["Write SQL."] * 5,
    ]
    raw = io_utils.read_jsonl(root / "raw/responses.jsonl")
    assert [r["idx"] for r in raw] == [3, 2, 1]
    assert all([s["sample_index"] for s in r["samples"]] == list(range(5)) for r in raw)
    manifest = io_utils.load_json(root / "manifest.json")
    stats = manifest["performance"]
    assert (stats["workers"], stats["completed_tasks"], stats["failed_tasks"]) == (2, 3, 0)
    assert stats["stage_latency_ms"] == {f"sample_{i}": 17 for i in range(5)}
    assert (stats["retry_count"], stats["total_tokens"]) == (15, 45)
    assert ask_qwen.require_credentials.call_count == 1
    assert run("--resume", "--workers", "4") == result
    assert ask_qwen.require_credentials.call_count == 1
    assert io_utils.load_json(root / "manifest.json") == manifest

    monkeypatch.setattr(ask_qwen, "ThreadPoolExecutor", lambda **kw: pytest.fail("serial pool"))
    run(run_id="serial")
    assert serial.calls == ["Use SQL."] * 5 + ["Write SQL."] * 5 + ["No skill."] * 5
    reference = root.parent / "serial"
    serial_manifest = io_utils.load_json(reference / "manifest.json")
    assert serial_manifest["performance"]["workers"] == 1
    for folder, metadata in ((reference, serial_manifest), (root, manifest)):
        snapshot = metadata["settings"].pop("prompt_input_path")
        assert Path(snapshot) == folder / "prompts/records.json"
    assert serial_manifest["settings"] == manifest["settings"]
    for name in ("parsed/samples.jsonl", "aggregated/consensus.jsonl",
                 "aggregated/aggregation_audit.jsonl", "aggregated/uncertainty_audit.jsonl",
                 "selected/annotations.json", "selected/decisions.jsonl"):
        assert (root / name).read_bytes() == (reference / name).read_bytes()


@pytest.mark.parametrize("stop", ["fail_fast", "interrupt", "write_error"])
def test_parallel_stop_and_resume_with_one_worker(job, monkeypatch, stop):
    run, root, resumed = job
    started = Barrier(2, timeout=5)
    release = Event()
    raw = root / "raw/responses.jsonl"

    class WorkerClient(Client):
        def __init__(self, *, settings, **kwargs):
            super().__init__()
            self.settings = settings

        def chat(self, messages, **kwargs):
            if not self.calls:
                started.wait()
                if json.loads(messages[0]["content"]) == "Write SQL.":
                    assert release.wait(5)
                elif stop == "fail_fast":
                    self.fail = {2}
            return super().chat(messages, **kwargs)

    def save(path, record):
        if record["idx"] == 3:
            release.set()
            if stop == "write_error":
                raise OSError("disk full")
        io_utils.append_jsonl(path, record)

    def progress(message, *args):
        if stop == "interrupt" and "status=" in message:
            raise KeyboardInterrupt()

    with monkeypatch.context() as patch:
        patch.setattr(ask_qwen, "QwenClient", WorkerClient)
        patch.setattr(ask_qwen, "append_jsonl", save)
        patch.setattr(ask_qwen.logger, "info", progress)
        expected = {"interrupt": KeyboardInterrupt, "fail_fast": RuntimeError, "write_error": OSError}
        with pytest.raises(expected[stop]):
            run("--workers", "2", "--fail-fast")

    rows = io_utils.read_jsonl(raw)
    assert [r["idx"] for r in rows] == ([] if stop == "write_error" else [3, 1])
    if stop == "fail_fast":
        assert [r["status"] for r in rows] == ["partial_failed", "complete"]
        assert io_utils.load_json(root / "manifest.json")["performance"]["failed_tasks"] == 1
    original = raw.read_bytes() if raw.exists() else b""
    assert run("--resume", "--workers", "1")["formal"] == 3
    assert raw.read_bytes().startswith(original)
    todo = {"fail_fast": ["Use SQL.", "No skill."], "interrupt": ["No skill."],
            "write_error": ["Use SQL.", "Write SQL.", "No skill."]}
    assert resumed.calls == [sentence for sentence in todo[stop] for _ in range(5)]
    manifest = io_utils.load_json(root / "manifest.json")
    assert manifest["status"] == "completed" and manifest["summary"]["total_calls"] == 15
    assert manifest["performance"]["workers"] == 1
    assert manifest["performance"]["completed_tasks"] == len(todo[stop])


@pytest.mark.parametrize("workers", ["0", "-2", "1.5"])
def test_invalid_workers_rejected_before_setup(job, workers):
    run, root, _ = job
    with pytest.raises(SystemExit) as exc:
        run("--workers", workers)
    assert exc.value.code == 2
    assert not root.exists() and not ask_qwen.require_credentials.called


def test_serial_checkpoint_without_performance_resumes_in_parallel(job):
    run, root, client = job
    client.fail = {7}
    with pytest.raises(RuntimeError, match="sampling failed"):
        run("--fail-fast")
    manifest = io_utils.load_json(root / "manifest.json")
    manifest.pop("performance")
    io_utils.atomic_write_json(root / "manifest.json", manifest)
    assert run("--resume", "--workers", "4")["formal"] == 3
    assert sorted(client.calls[10:]) == ["No skill."] * 5 + ["Write SQL."] * 5
    stats = io_utils.load_json(root / "manifest.json")["performance"]
    assert (stats["workers"], stats["completed_tasks"], stats["total_tokens"]) == (4, 2, 30)


def test_powershell_forwards_workers_input_and_resume(tmp_path):
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        pytest.skip("PowerShell unavailable")
    capture = tmp_path / "capture.ps1"
    capture.write_text("$args | ConvertTo-Json -Compress\n$global:LASTEXITCODE = 0\n")
    script = ROOT / "scripts/self_annotator/run.ps1"
    result = subprocess.run([
        shell, "-NoProfile", "-NonInteractive", "-File", str(script), "-RunId", "test",
        "-Input", "custom input.json", "-Limit", "3", "-Resume", "-Workers", "4",
        "-FailFast", "-PythonExecutable", str(capture),
    ], capture_output=True, text=True, check=True)
    args = runner.parse_args(json.loads(result.stdout)[1:])
    assert (args.input, args.limit, args.workers) == ("custom input.json", 3, 4)
    assert args.resume and args.fail_fast


def test_powershell_requires_input_only_for_annotation(tmp_path):
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if not shell:
        pytest.skip("PowerShell unavailable")
    capture = tmp_path / "capture.ps1"
    capture.write_text("$args | ConvertTo-Json -Compress\n$global:LASTEXITCODE = 0\n")
    command = [
        shell, "-NoProfile", "-NonInteractive", "-File", str(ROOT / "scripts/self_annotator/run.ps1"),
        "-RunId", "test", "-PythonExecutable", str(capture),
    ]
    for args in ([], ["-Resume"]):
        result = subprocess.run([*command, *args], capture_output=True, text=True)
        assert result.returncode != 0 and "-InputPath" in result.stderr
    result = subprocess.run([*command, "-ReaggregateFrom", "source run"],
                            capture_output=True, text=True, check=True)
    forwarded = json.loads(result.stdout)
    assert forwarded[0].endswith("reaggregate.py") and "--input" not in forwarded
    assert forwarded[forwarded.index("--source-run-root") + 1] == "source run"


def test_raw_change_after_interruption_cannot_reuse_old_decision(job, monkeypatch):
    run, root, client = job
    run()
    raw = root / "raw/responses.jsonl"
    updated = io_utils.read_jsonl(raw)[0]
    for sample in updated["samples"]:
        sample["content"] = json.dumps({"annotated_sentence": updated["sentence"]})
    io_utils.append_jsonl(raw, updated)
    parse = spy(monkeypatch, parse_answers, "parse_response_content_detailed")
    assert run("--resume")["formal"] == 3
    assert len(client.calls) == 15 and parse.call_count == 5
    assert io_utils.read_jsonl(root / "selected/decisions.jsonl")[-1]["status"] == "negative"


def test_first_resume_without_cache_publishes_once_without_credentials(job, monkeypatch):
    run, root, client = job
    result = run()
    manifest = io_utils.load_json(root / "manifest.json")
    manifest.pop("postprocessing")
    io_utils.atomic_write_json(root / "manifest.json", manifest)
    monkeypatch.setattr(ask_qwen, "require_credentials", lambda *_: pytest.fail("online"))
    parse = spy(monkeypatch, parse_answers, "parse_raw_records")
    assert run("--resume") == run("--resume") == result
    assert parse.call_count == 1 and len(client.calls) == 15


def test_failed_publication_recovers_without_resampling(job, monkeypatch):
    run, root, client = job
    client.fail = {6, 7, 8}
    run()
    with monkeypatch.context() as stop:
        stop.setattr(selection, "write_selection_outputs", Mock(side_effect=OSError("disk failure")))
        with pytest.raises(OSError, match="disk failure"):
            run("--resume")
    assert len(client.calls) == 20
    assert run("--resume")["formal"] == 3
    assert len(client.calls) == 20
    assert io_utils.read_jsonl(root / "selected/decisions.jsonl")[0]["status"] == "accepted"


def test_template_is_checked_only_at_load(job, tmp_path, monkeypatch):
    run, _, _ = job

    class CheckedTemplate(str):
        def count(self, *args):
            pytest.fail("Repeated placeholder check")

    template = tmp_path / "template.txt"
    template.write_text("<sentence_json> <sentence_json>", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one"):
        run()
    monkeypatch.setattr(runner, "load_prompt_template", lambda *_: CheckedTemplate("<sentence_json>"))
    assert run()["records"] == 3


@pytest.mark.parametrize("value", [3.0, True, 4, None])
def test_vote_threshold_requires_exact_integer(value):
    config = load_config(ROOT / "config/self_annotator_qwen.json")
    config["aggregation"]["min_valid_samples"] = value
    with pytest.raises(ValueError, match="exactly 3"):
        ask_qwen.validate_config(config)


def test_raw_metadata_is_optional_for_resume_and_reaggregation(job, tmp_path):
    from self_annotator.reaggregate import reaggregate_run
    run, root, client = job
    run()
    path = root / "raw/responses.jsonl"
    rows = io_utils.read_jsonl(path)
    rows[0].update(model="other-model", prompt=None)
    rows[1].update(prompt="   ", note="archived")
    for key in ("model", "prompt", "created_at"):
        rows[2].pop(key)
    io_utils.atomic_write_jsonl(path, rows)

    assert run("--resume")["records"] == 3
    result = reaggregate_run(source_root=root, run_id="regroup",
                             config=io_utils.load_json(tmp_path / "config.json"))
    assert result["summary"]["parsed_samples"] == 15
    assert io_utils.read_jsonl(path) == rows
    assert len(client.calls) == 15


@pytest.mark.parametrize("field", ["idx", "run_id", "sentence", "samples", "status"])
def test_mixed_raw_is_rejected_by_all_readers(job, tmp_path, field):
    from self_annotator.reaggregate import reaggregate_run
    run, root, client = job
    run()
    config = tmp_path / "config.json"
    path = root / "raw/responses.jsonl"
    row = io_utils.read_jsonl(path)[0]
    if field == "samples":
        row[field][0]["sample_index"] = 3
    elif field == "idx":
        row[field] = 999
    elif field == "status":
        row[field] = "failed"
    else:
        row[field] = "other-run"
    io_utils.append_jsonl(path, row)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        run("--resume")
    with pytest.raises(ValueError):
        reaggregate_run(source_root=root, run_id="regroup", config=io_utils.load_json(config))
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert not (root.parent / "regroup").exists()
    assert len(client.calls) == 15


def test_raw_reader_rejects_another_run(job):
    run, root, _ = job
    run()
    run(run_id="other")
    target = root / "parsed/samples.jsonl"
    before = target.stat().st_mtime_ns
    with pytest.raises(ValueError):
        ask_qwen.load_latest_query_records(
            root.parent / "other/raw/responses.jsonl",
            io_utils.load_json(root / "manifest.json"),
            io_utils.load_json(root / "prompts/records.json"),
        )
    assert target.stat().st_mtime_ns == before


def test_same_size_raw_swap_does_not_bypass_resume_cache(job):
    run, root, client = job
    run()
    path = root / "raw/responses.jsonl"
    stat = path.stat()
    data = path.read_bytes().replace(b"trial", b"other", 1)
    assert data != path.read_bytes()
    path.write_bytes(data)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(ValueError, match="Raw answer"):
        run("--resume")
    assert len(client.calls) == 15


def test_reaggregate_does_not_publish_truncated_results(job, tmp_path):
    from self_annotator.reaggregate import reaggregate_run
    run, root, _ = job
    run()
    raw = root / "raw/responses.jsonl"
    io_utils.atomic_write_jsonl(raw, io_utils.read_jsonl(raw)[:-1])
    parsed = root / "parsed/samples.jsonl"
    before = parsed.read_bytes()
    with pytest.raises(ValueError, match="Missing raw answers"):
        reaggregate_run(source_root=root, run_id="truncated-replay",
                        config=io_utils.load_json(tmp_path / "config.json"))
    assert parsed.read_bytes() == before
    assert not (root.parent / "truncated-replay").exists()


@pytest.mark.parametrize("replacement", ["null", "sentence", "same_size", "boolean"])
def test_formal_annotations_are_bound_to_decisions_and_repaired_offline(job, tmp_path, replacement):
    run, root, client = job
    run()
    path = root / "selected/annotations.json"
    original, stamp = path.read_bytes(), path.stat()
    rows = io_utils.load_json(path)
    if replacement == "null":
        rows = [None] * len(rows)
    elif replacement == "boolean":
        rows[0]["has_skill"] = bool(rows[0]["has_skill"])
    else:
        rows[0]["sentence"] = "X" + rows[0]["sentence"][1:]
    io_utils.atomic_write_json(path, rows)
    if replacement == "same_size":
        assert path.stat().st_size == stamp.st_size
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    with pytest.raises(ValueError, match="annotations.json"):
        validate(tmp_path / "config.json", "trial")
    if replacement in ("sentence", "boolean"):
        manifest = io_utils.load_json(root / "manifest.json")
        manifest["annotations_sha256"] = io_utils.sha256_file(path)
        io_utils.atomic_write_json(root / "manifest.json", manifest)
        with pytest.raises(ValueError, match="selected decisions"):
            validate(tmp_path / "config.json", "trial")
    run("--resume")
    assert len(client.calls) == 15 and path.read_bytes() == original
    assert validate(tmp_path / "config.json", "trial")["status"] == "valid"


@pytest.mark.parametrize("key", ARTIFACTS)
@pytest.mark.parametrize("damage", ["missing", "wrong"])
def test_resume_checks_every_cached_publication(job, tmp_path, key, damage):
    run, root, client = job
    expected = run()
    path = root / "manifest.json"
    manifest = io_utils.load_json(path)
    digest = manifest.pop(key)
    if damage == "wrong":
        manifest[key] = "0" * 64
    io_utils.atomic_write_json(path, manifest)
    assert run("--resume") == expected
    assert io_utils.load_json(path)[key] == digest and len(client.calls) == 15
    assert validate(tmp_path / "config.json", "trial") == expected


def test_internal_submodules_expose_no_standalone_cli():
    for module in (generate_prompts, ask_qwen, parse_answers, consensus, selection):
        assert not hasattr(module, "main")


def test_changed_consensus_is_detected_by_validator(job, tmp_path):
    run, root, _ = job
    expected = run()
    cfg = tmp_path / "config.json"
    assert validate(cfg, "trial") == expected
    path = root / "aggregated/consensus.jsonl"
    rows = io_utils.read_jsonl(path)
    rows[0]["sentence"] = "different"
    io_utils.atomic_write_jsonl(path, rows)
    manifest = io_utils.load_json(root / "manifest.json")
    manifest["consensus_sha256"] = io_utils.sha256_file(path)
    io_utils.atomic_write_json(root / "manifest.json", manifest)
    with pytest.raises(ValueError, match="consensus"):
        validate(cfg, "trial")


@pytest.mark.parametrize("tail_kind", ["torn_json", "torn_utf8", "no_newline"])
def test_torn_tail_raw_log_recovers_and_committed_corruption_fails(job, monkeypatch, tail_kind):
    run, root, client = job
    raw = root / "raw/responses.jsonl"
    append = ask_qwen.append_jsonl

    def crash(path, row):
        if row["idx"] == 1:
            if tail_kind == "no_newline":
                with path.open("ab") as stream:
                    stream.write(json.dumps(row).encode("utf-8"))
            elif tail_kind == "torn_json":
                with path.open("ab") as stream:
                    stream.write(b'{"idx":1,"status":')
            else:
                with path.open("ab") as stream:
                    stream.write(b'{"sentence":"\xe4\xb8')
            raise OSError("power loss")
        append(path, row)

    with monkeypatch.context() as patch_ctx:
        patch_ctx.setattr(ask_qwen, "append_jsonl", crash)
        with pytest.raises(OSError, match="power loss"):
            run()
    assert run("--resume")["formal"] == 3
    assert raw.read_bytes().endswith(b"\n")
    assert sorted(r["idx"] for r in io_utils.read_jsonl(raw)) == [1, 2, 3]

    with raw.open("ab") as stream:
        stream.write(b'{"idx":\n')
    with pytest.raises(ValueError):
        run("--resume")


def test_resume_with_relocated_input_and_run_root_reuses_saved_limit(job, tmp_path):
    run, root, client = job
    custom_input = tmp_path / "external_input.json"
    io_utils.atomic_write_json(custom_input, [
        {"idx": 10, "sentence": "Use SQL."},
        {"idx": 11, "sentence": "Write SQL."},
        {"idx": 12, "sentence": "Ignore beyond limit."},
    ])
    client.fail = {6, 7, 8}
    assert run("--limit", "2", source=custom_input, run_id="portable")["formal"] == 1
    old_root = root.parent / "portable"
    moved_runs = tmp_path / "migrated_runs"
    shutil.move(str(root.parent), str(moved_runs))
    moved_input = custom_input.rename(tmp_path / "moved input.json")

    cfg_path = tmp_path / "config.json"
    cfg = io_utils.load_json(cfg_path)
    cfg["output"]["runs_root"] = str(moved_runs)
    io_utils.atomic_write_json(cfg_path, cfg)

    client.fail.clear()
    with pytest.raises(FileNotFoundError, match="--input"):
        run("--resume", run_id="portable", source=custom_input)
    resumed = run("--resume", run_id="portable", source=moved_input)
    assert resumed["records"] == 2 and resumed["formal"] == 2
    assert not old_root.exists()


@pytest.mark.parametrize("target_mod,target_file", [
    (runner, "records.json"),
    (ask_qwen, "manifest.json"),
])
def test_failed_initial_snapshot_write_leaves_no_deadlocked_directory(job, monkeypatch, target_mod, target_file):
    run, root, _ = job
    original = target_mod.atomic_write_json

    def fail_write(path, payload):
        if path.name == target_file:
            raise OSError("initial snapshot write failed")
        original(path, payload)

    monkeypatch.setattr(target_mod, "atomic_write_json", fail_write)
    with pytest.raises(OSError, match="initial snapshot write failed"):
        run(run_id="atomic-init")
    assert not (root.parent / "atomic-init").exists()
