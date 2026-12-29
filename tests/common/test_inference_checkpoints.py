"""End-to-end baseline persistence, with real three-stage parsing and offline clients."""

from collections import Counter
import json
import signal

import pytest

from tests import test_trf_inference as fixture
from common import io_utils
from self_annotator.config import load_config
from common.inference_outputs import RESULT_FILE_NAMES
from common.io_utils import load_json, read_jsonl
from common.run_contract import bind_checkpoint, checkpoint_identity
from helpfulness_inference import preview as helpfulness_preview
from helpfulness_inference import runner as helpfulness
from trf_inference import preview as trf_preview
from trf_inference import runner as trf


@pytest.fixture(params=[trf, helpfulness], ids=["trf", "helpfulness"])
def baseline(request, tmp_path, monkeypatch):
    return make_baseline(request.param, tmp_path, monkeypatch)


def make_baseline(runner, tmp_path, monkeypatch):
    fixture.TrfRunTests().make_fixture(tmp_path)
    rows = [{"idx": i, "sentence": f"Use SQL {i}"} for i in range(1, 5)]
    fixture.write_json(tmp_path / fixture.FIXTURE_PATHS["query_input"], rows)
    fixture.write_pickle(tmp_path / fixture.FIXTURE_PATHS["query_embeddings"],
                         {r["idx"]: [1., 0.] for r in rows})
    monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(runner, "require_credentials", lambda *_: ("secret", "https://invalid.local"))
    flags = fixture.REQUIRED_CLI if runner is trf else fixture.REQUIRED_CLI[:6]
    from tests.run_fixtures import publish_targets
    flags = [*flags, "--query-decisions", str(publish_targets(tmp_path / fixture.FIXTURE_PATHS["query_input"]))]
    root = tmp_path / "output" / runner.__package__ / "base"
    calls = []

    def run(*extra, fail=None, progress=None):
        class Client:
            def chat(self, messages, **kwargs):
                sentence = json.loads(messages[0]["content"].split("Target sentence: ")[1].splitlines()[0])
                idx = int(sentence[-1])
                stage = (len(messages) + 3) // 2
                calls.append((idx, stage))
                if (idx, stage) == fail:
                    raise TimeoutError("secret")
                assert 'Preliminary annotation: {"has_skill": true, "skills": ["SQL"]}' in messages[0]["content"]
                if stage == 2:
                    reply = {"trfs": ["sql"]} if runner is trf else {"helpfulness": [
                        {"example_id": n, "score": n, "reason": sentence} for n in (1, 2)]}
                else:
                    reply = {"annotated_sentence": sentence.replace("SQL", "<skill>SQL</skill>")}
                return {"content": json.dumps(reply), "usage": {"total_tokens": 7}}

        args = runner.parse_args(["--run-id", "base", *flags, *extra])
        return runner.run(args, client_factory=lambda **_: Client(), progress=progress)

    return runner, root, run, calls


@pytest.mark.parametrize("preview,label", [(trf_preview, "TRF"), (helpfulness_preview, "Helpfulness")])
def test_offline_preview_writes_only_prompt_records(preview, label, tmp_path, monkeypatch, capsys):
    fixture.TrfRunTests().make_fixture(tmp_path)
    monkeypatch.setattr(preview, "PROJECT_ROOT", tmp_path)
    flags = fixture.REQUIRED_CLI if preview is trf_preview else fixture.REQUIRED_CLI[:6]
    args = ["--run-id", "offline", *flags]
    base = tmp_path / "output" / preview.__package__
    assert preview.main([*args, "--resume"]) == 1
    assert f"{label} preview failed: --resume" in capsys.readouterr().err
    assert preview.main(["--run-id", "../bad", *flags]) == 1
    assert "run-id must start" in capsys.readouterr().err
    assert not base.exists()

    assert preview.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    root = base / ".previews" / "offline"
    assert result["preview_root"] == str(root) and result["queries"] == 1
    if preview is helpfulness_preview:
        assert result["resolved_inputs"]["query_input"] == str(tmp_path / fixture.FIXTURE_PATHS["query_input"])
    else:
        assert "resolved_inputs" not in result
    path = root / "prompts" / "records.json"
    assert [p for p in base.rglob("*") if p.is_file()] == [path]
    records = load_json(path)
    assert len(records) == 1 and records[0]["sentence"] == "SQL"
    assert preview.main(args) == 1
    assert f"{label} preview failed" in capsys.readouterr().err
    assert load_json(path) == records


def test_baseline_rejects_versioned_annotation_config_before_writing(baseline, tmp_path):
    _, root, run, calls = baseline
    path = tmp_path / "config/self_annotator_qwen.json"
    config = load_config(fixture.PROJECT_ROOT / "config/self_annotator_qwen.json")
    config["prompt"]["version"] = "retired"
    fixture.write_json(path, {k:v for k,v in config.items() if k != "aggregation"})
    with pytest.raises(ValueError, match="template"):
        run()
    assert not root.exists() and not calls


@pytest.mark.parametrize("workers", ["1", "3"])
def test_each_conversation_syncs_but_only_one_full_publication(baseline, monkeypatch, workers):
    runner, root, run, calls = baseline
    writes = Counter()
    original = io_utils._atomic_write
    append = runner.append_jsonl
    stored = []

    def observe(path, text):
        writes[path.name] += 1
        original(path, text)

    def track(path, attempt):
        assert path == root / "attempts.jsonl"
        assert not (root / "process.jsonl").exists()
        append(path, attempt)
        stored.append(attempt)
        assert read_jsonl(path) == stored

    monkeypatch.setattr(io_utils, "_atomic_write", observe)
    monkeypatch.setattr(runner, "append_jsonl", track)
    result = run("--workers", workers)
    assert result["statuses"] == {"complete": 4}
    assert len(calls) == 8 and len(stored) == 4
    assert not (root / "checkpoint_updates.jsonl").exists()
    assert writes == Counter({"records.json": 1, "manifest.json": 2, "summary.json": 1,
                              **{name: 1 for name in RESULT_FILE_NAMES}})
    for name in RESULT_FILE_NAMES:
        assert [r["idx"] for r in read_jsonl(root / name)] == [1, 2, 3, 4]
    manifest = load_json(root / "manifest.json")
    assert manifest["summary"] == load_json(root / "summary.json")
    assert manifest["performance"]["checkpoint_writes"] == 4
    assert manifest["performance"]["checkpoint_seconds"] >= 0
    assert manifest["summary"]["usage_all_attempts"]["total_tokens"] == 56
    if runner is helpfulness:
        by_idx = {row["idx"]: row["stage3_prompt"] for row in stored}
        for row in read_jsonl(root / "prompts.jsonl"):
            assert row["prompts"]["stage3"] == by_idx[row["idx"]]
            assert f'Use SQL {row["idx"]}' in row["prompts"]["stage3"]


@pytest.mark.parametrize("stop", ["before", "torn_json", "torn_utf8", "no_newline", "after"])
def test_resume_only_missing_conversations_preserves_permanent_log(baseline, monkeypatch, stop):
    runner, root, run, calls = baseline
    path = root / "attempts.jsonl"
    append = runner.append_jsonl

    def crash(file, row):
        if row["idx"] != 2:
            append(file, row)
            return
        if stop == "after":
            append(file, row)
        elif stop != "before":
            tail = {"torn_json": b'{"idx":2', "torn_utf8": b'{"content":"\xe4\xb8',
                    "no_newline": json.dumps(row).encode()}[stop]
            with file.open("ab") as stream:
                stream.write(tail)
        raise OSError("simulated disk fault")

    with monkeypatch.context() as patch:
        patch.setattr(runner, "append_jsonl", crash)
        with pytest.raises(OSError, match="disk fault"):
            run()
    assert len(calls) == 4 and not (root / "summary.json").exists()
    prefix = path.read_bytes().splitlines(keepends=True)[0]
    calls.clear()
    result = run("--resume", "--workers", "2")
    first_missing = 3 if stop in ("after", "no_newline") else 2
    assert sorted(calls) == [(i, j) for i in range(first_missing, 5) for j in (2, 3)]
    assert path.read_bytes().startswith(prefix) and path.read_bytes().endswith(b"\n")
    assert sorted(r["idx"] for r in read_jsonl(path)) == [1, 2, 3, 4]
    assert result["attempt_records"] == 4 and result["usage_all_attempts"]["total_tokens"] == 56


@pytest.mark.parametrize("bad", [b'{"idx":\n', b'{"idx":777}\n', b'{"idx":2,"status":"complete"}\n'])
def test_committed_corruption_fails_before_any_change(baseline, monkeypatch, bad):
    runner, root, run, calls = baseline
    run(fail=(2, 2))
    with (root / "attempts.jsonl").open("ab") as stream:
        stream.write(bad + b'{"torn":')
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    monkeypatch.setattr(runner, "require_credentials", lambda *_: pytest.fail("unexpected online retry"))
    with pytest.raises(ValueError):
        run("--resume")
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


def test_ctrl_c_during_append_publishes_aligned_rows_and_resumes_failed_query(baseline, monkeypatch):
    runner, root, run, calls = baseline
    append = runner.append_jsonl

    def interrupt(path, row):
        if row["idx"] == 2:
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        append(path, row)

    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(runner, "append_jsonl", interrupt)
            with pytest.raises(KeyboardInterrupt):
                run(fail=(1, 2))
    finally:
        signal.signal(signal.SIGINT, previous)
    assert [r["status"] for r in read_jsonl(root / "statuses.jsonl")] == [
        "request_error", "complete", "pending", "pending"]
    summary = load_json(root / "summary.json")
    assert summary["attempt_records"] == 2 and summary["successful_stage_calls"] == 2
    assert load_json(root / "manifest.json")["summary"] == summary
    calls.clear()
    result = run("--resume")
    assert calls == [(i, j) for i in (1, 3, 4) for j in (2, 3)]
    assert [r["idx"] for r in read_jsonl(root / "attempts.jsonl")] == [1, 2, 1, 3, 4]
    assert result["statuses"] == {"complete": 4}
    assert result["attempt_records"] == 5 and result["usage_all_attempts"]["total_tokens"] == 56


def test_last_append_survives_partial_output_failure_without_online_retry(baseline, monkeypatch):
    runner, root, run, calls = baseline
    original = io_utils._atomic_write

    def fail(path, text):
        if path.name == "process.jsonl":
            raise OSError("projection failure")
        original(path, text)

    with monkeypatch.context() as patch:
        patch.setattr(io_utils, "_atomic_write", fail)
        with pytest.raises(OSError, match="projection failure"):
            run()
    log = (root / "attempts.jsonl").read_bytes()
    assert len(read_jsonl(root / "attempts.jsonl")) == 4
    monkeypatch.setattr(runner, "require_credentials", lambda *_: pytest.fail("no online work"))
    calls.clear()
    result = run("--resume")
    assert calls == [] and result["statuses"] == {"complete": 4}
    assert (root / "attempts.jsonl").read_bytes() == log
    assert len(read_jsonl(root / "process.jsonl")) == 4
    assert load_json(root / "manifest.json")["summary"] == load_json(root / "summary.json")


def test_resume_checks_input_before_repairing_interrupted_log(baseline):
    _, root, run, calls = baseline
    run()
    log = root / "attempts.jsonl"
    with log.open("ab") as stream:
        stream.write(b'{"idx":')
    path = root / "prompts/records.json"
    rows = load_json(path)
    rows[0]["sentence"] += " changed"
    io_utils.atomic_write_json(path, rows)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    calls.clear()
    with pytest.raises(FileExistsError):
        run()
    with pytest.raises(ValueError, match="new run-id"):
        run("--resume")
    assert not calls
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_baseline_records_have_explicit_branch_and_no_prompt_labels(baseline):
    runner, root, run, _ = baseline
    run()
    manifest = load_json(root / "manifest.json")
    assert manifest["mode"] == "inference"
    assert not {"template_sha256", "prompts_sha256", "published_prompt_hashes"} & manifest.keys()
    assert "prompts.jsonl" not in manifest["results_sha256"]
    assert all("prompt_sha256" not in row for row in read_jsonl(root / "attempts.jsonl"))
    assert manifest["branch"] == runner.__package__.removesuffix("_inference")
    assert manifest["provider"]["resolved"] == "qwen"
    for name in ("manifest.json", "prompts/records.json", *RESULT_FILE_NAMES):
        assert "prompt_version" not in (root / name).read_text(encoding="utf-8")
    assert not (root / "results.jsonl").exists()


@pytest.mark.parametrize("damage", ["missing", "branch", "run_id", "checkpoint_sha256", "spans", "parsed", "manifest", "prompt_version"])
def test_foreign_attempts_refused_before_repair(baseline, damage):
    _, root, run, calls = baseline
    run()
    log = root / "attempts.jsonl"
    rows = read_jsonl(log)
    if damage == "manifest":
        path = root / "manifest.json"
        io_utils.atomic_write_json(path, {**load_json(path), "prompt_version": "obsolete"})
    elif damage == "missing":
        for key in ("branch", "run_id", "checkpoint_sha256"):
            rows[0].pop(key, None)
    elif damage == "parsed":
        rows[0]["parsed"]["stage3"]["spans"][0]["start"] = 100
    elif damage == "spans":
        rows[0]["prediction"]["spans"][0]["end"] = 200
    else:
        rows[0][damage] = "other"
    io_utils.atomic_write_jsonl(log, rows)
    with log.open("ab") as file:
        file.write(b'{"idx":')
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        run("--resume")
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert len(calls) == 8


def test_resume_reuses_all_three_saved_prompts(baseline, monkeypatch):
    from helpfulness_inference import core
    module, root, run, calls = baseline
    run(fail=(1, 3))
    path = root / "prompts/records.json"
    records = load_json(path)
    records[0]["prompts"]["stage2"] += " updated"
    records[0]["prompts"]["stage3"] += " frozen guidance"
    io_utils.atomic_write_json(path, records)
    monkeypatch.setattr(module, "build_prompts", lambda *_: pytest.fail("Unexpected re-render"))
    monkeypatch.setattr(core, "build_stage3_prompt", lambda *_: pytest.fail("Unexpected re-render"))
    assert run("--resume")["statuses"] == {"complete": 4}
    assert calls[8:] == [(1, 2), (1, 3)]
    published = read_jsonl(root / "prompts.jsonl")
    assert published[0]["prompts"] == records[0]["prompts"]
    assert published[1]["prompts"] == records[1]["prompts"]


def test_pending_helpfulness_missing_target_is_not_sent_on_resume(tmp_path, monkeypatch):
    _, root, run, calls = make_baseline(helpfulness, tmp_path, monkeypatch)
    run(fail=(1, 3))
    path = root / "prompts/records.json"
    records = load_json(path)
    records[0]["prompts"]["stage3"] = "Return annotated_sentence without the target"
    io_utils.atomic_write_json(path, records)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Stage 3 task"):
        run("--resume")
    assert len(calls) == 8
    assert path.read_bytes() == before


def test_saved_reason_limit_is_required_and_applies_on_replay(tmp_path, monkeypatch):
    from common.inference_outputs import _validate_attempt
    _, root, run, calls = make_baseline(helpfulness, tmp_path, monkeypatch)
    run()
    path = root / "prompts/records.json"
    records = load_json(path)
    assert records[0]["max_reason_words"] == 16
    manifest = load_json(root / "manifest.json")
    attempt = read_jsonl(root / "attempts.jsonl")[0]
    attempt.pop("checkpoint_sha256")
    ratings = attempt["parsed"]["stage2"]
    ratings["helpfulness"][0]["reason"] = "word " * 17
    attempt["responses"]["stage2"]["content"] = json.dumps(ratings)
    with pytest.raises(ValueError, match="exceeds 16 words"):
        _validate_attempt(bind_checkpoint(attempt, manifest["config_sha256"]), records[0], manifest)
    records[0].pop("max_reason_words")
    with pytest.raises(ValueError, match="max_reason_words"):
        _validate_attempt(bind_checkpoint(attempt, manifest["config_sha256"]), records[0], manifest)
    records[0]["max_reason_words"] = 16
    ratings["helpfulness"][0]["reason"] = "  "
    attempt["responses"]["stage2"]["content"] = json.dumps(ratings)
    with pytest.raises(ValueError, match="non-empty"):
        _validate_attempt(bind_checkpoint(attempt, manifest["config_sha256"]), records[0], manifest)
    assert len(calls) == 8


def test_legacy_prompt_hashes_cannot_replace_current_input_digest(baseline):
    _, root, run, calls = baseline
    run(fail=(1, 3))
    manifest = load_json(root / "manifest.json")
    manifest.pop("input_sha256")
    manifest.update(template_sha256="a" * 64, prompts_sha256="b" * 64)
    manifest["results_sha256"]["prompts.jsonl"] = "c" * 64
    manifest["config_sha256"] = checkpoint_identity(manifest)
    io_utils.atomic_write_json(root / "manifest.json", manifest)
    path = root / "attempts.jsonl"
    attempts = read_jsonl(path)
    for row in attempts:
        row.pop("checkpoint_sha256")
        row["prompt_sha256"] = "d" * 64
    io_utils.atomic_write_jsonl(path, [bind_checkpoint(row, manifest["config_sha256"]) for row in attempts])
    committed = path.read_bytes()

    with pytest.raises(ValueError, match="Baseline queries|Incompatible"):
        run("--resume")
    assert len(calls) == 8
    assert path.read_bytes() == committed
    assert load_json(root/"manifest.json") == manifest


def test_baseline_fields_are_checked_before_replay_even_with_valid_digests(baseline):
    from common.provenance import check_inference_source
    from common.run_contract import require_run_header

    from tests.run_fixtures import with_extra_field

    _, root, run, calls = baseline
    run()
    path = root / "manifest.json"
    original = load_json(path)
    branch = original["branch"]
    require_run_header(original, "inference", branch)
    layers = [(), ("settings",), ("settings", "upstream"), ("settings", "inputs"),
              ("settings", "inputs", "query_input")]
    if branch == "trf":
        layers.append(("settings", "upstream", "trf"))
    for layer in layers:
        for field in ("schema_version", "prompt_schema", "parser_version", "future"):
            damaged = with_extra_field(original, layer, field)
            if layer:
                with pytest.raises(ValueError, match=field):
                    check_inference_source(damaged["settings"], branch)
            with pytest.raises(ValueError, match=field):
                require_run_header(damaged, "inference", branch)
            io_utils.atomic_write_json(path, damaged)
            with pytest.raises(ValueError, match=field):
                run("--resume")
            assert load_json(path) == damaged
    assert len(calls) == 8


@pytest.mark.parametrize("field", ["prompts.jsonl", "nested/prompts.jsonl", "prompt_version",
                                   "prompt_sha256", "prompt_input_sha256", "published_prompt_hashes"])
def test_rejects_retired_prompt_metadata_even_with_current_input_digest(baseline, field):
    from tests.run_fixtures import with_extra_field

    _, root, run, calls = baseline
    run()
    path = root / "manifest.json"
    published = field.endswith(".jsonl")
    layer = "results_sha256" if published else "settings"
    manifest = with_extra_field(load_json(path), (layer,), field, "a" * 64)
    io_utils.atomic_write_json(path, manifest)
    with pytest.raises(ValueError, match="prompt metadata" if published else field):
        run("--resume")
    assert load_json(path) == manifest and len(calls) == 8


@pytest.mark.parametrize("baseline", [helpfulness], indirect=True)
@pytest.mark.parametrize("damage", ["missing", "ratings", "failed_call"])
def test_stage3_requires_prompt_and_valid_ratings(baseline, damage):
    _, root, run, calls = baseline
    run(fail=(1, 3) if damage == "failed_call" else None)
    log = root / "attempts.jsonl"
    rows = read_jsonl(log)
    if damage == "ratings":
        rows[0]["responses"]["stage2"]["content"] = '{"helpfulness":[]}'
    else:
        rows[0]["stage3_prompt"] = None
    # Rebind the row to exercise the stage and rating checks.
    rows[0].pop("checkpoint_sha256")
    rows[0] = bind_checkpoint(rows[0], load_json(root / "manifest.json")["config_sha256"])
    io_utils.atomic_write_jsonl(log, rows)
    with pytest.raises(ValueError, match="Invalid attempt"):
        run("--resume")
    assert len(calls) == 8
    assert rows == read_jsonl(log)


@pytest.mark.parametrize("name", ["predictions.jsonl", "statuses.jsonl", "process.jsonl"])
def test_published_results_verified_and_repairable_without_calls(baseline, name):
    from common.run_contract import published_result
    _, root, run, calls = baseline
    run()
    path = root / name
    original = path.read_bytes()
    rows = read_jsonl(path)
    header = load_json(root / "manifest.json")
    assert list(published_result(root, header, name).values()) == rows
    if name == "predictions.jsonl":
        rows[0]["prediction"] = {"has_skill": False, "spans": []}
    elif name == "statuses.jsonl":
        rows[0]["status"] = "pending"
    else:
        rows[0]["responses"]["stage1"]["content"] += " changed"
    io_utils.atomic_write_jsonl(path, rows)
    with pytest.raises(ValueError, match="Published result"):
        published_result(root, header, name)
    calls.clear()
    run("--resume")
    assert not calls and path.read_bytes() == original
    assert published_result(root, load_json(root / "manifest.json"), name)


def test_same_run_and_prompts_cannot_import_other_model_attempts(baseline, tmp_path, monkeypatch):
    runner, root, run, calls = baseline
    run("--model", "A")
    with monkeypatch.context() as patch:
        _, other, foreign_run, _ = make_baseline(runner, tmp_path / "second", patch)
        foreign_run("--model", "B")
        assert load_json(root / "prompts/records.json") == load_json(other / "prompts/records.json")
        (root / "attempts.jsonl").write_bytes((other / "attempts.jsonl").read_bytes())
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="Invalid attempt"):
        run("--model", "A", "--resume")
    assert len(calls) == 8
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_first_response_is_bound_even_when_final_spans_match(baseline):
    _, root, run, calls = baseline
    run()
    path = root / "attempts.jsonl"
    rows = read_jsonl(path)
    rows[0]["responses"]["stage1"]["content"] = '{"has_skill":false,"skills":[]}'
    io_utils.atomic_write_jsonl(path, rows)
    with pytest.raises(ValueError, match="Invalid attempt"):
        run("--resume")
    assert len(calls) == 8


@pytest.mark.parametrize("missing", [False, True])
def test_lost_permanent_attempts_block_tail_repair_and_requests(baseline, missing):
    _, root, run, calls = baseline
    run()
    path = root / "attempts.jsonl"
    if missing:
        path.unlink()
    else:
        path.write_bytes(path.read_bytes().splitlines(keepends=True)[0] + b'{"idx":')
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="checkpoint progress"):
        run("--resume")
    assert len(calls) == 8
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_resume_without_input_flags_skips_vectors_and_completed_resume_is_readonly(baseline, tmp_path):
    module, root, run, calls = baseline
    run(fail=(2, 2))
    for pkl in (tmp_path / "output/context_embeddings").glob("*.pkl"):
        pkl.unlink()
    calls.clear()
    resumed = module.run(
        module.parse_args(["--run-id", "base", "--resume"]),
        client_factory=lambda **_: type("C", (), {
            "chat": lambda self, messages, **kw: {
                "content": json.dumps(
                    ({"trfs": ["sql"]} if module is trf else {"helpfulness": [
                        {"example_id": n, "score": n, "reason": "Use SQL 2"} for n in (1, 2)]})
                    if len(messages) == 1
                    else {"annotated_sentence": "Use <skill>SQL</skill> 2"}
                ),
                "usage": {"total_tokens": 7},
            }
        })(),
    )
    assert resumed["statuses"] == {"complete": 4}
    assert calls == []

    snapshot = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()}
    again = module.run(
        module.parse_args(["--run-id", "base", "--resume"]),
        client_factory=lambda **_: pytest.fail("completed run must not invoke client"),
    )
    assert again["statuses"] == {"complete": 4}
    assert snapshot == {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()}
