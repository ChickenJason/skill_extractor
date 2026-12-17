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
from common.run_contract import bind_checkpoint
from helpfulness_inference import runner as helpfulness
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
    root = tmp_path / "output" / runner.__package__ / "base"
    calls = []

    def run(*extra, fail=None, progress=None):
        class Client:
            def chat(self, messages, **kwargs):
                sentence = json.loads(messages[0]["content"].split("Target sentence: ")[-1])
                idx = int(sentence[-1])
                stage = (len(messages) + 1) // 2
                calls.append((idx, stage))
                if (idx, stage) == fail:
                    raise RuntimeError("secret")
                if stage == 1:
                    reply = {"has_skill": True, "skills": ["SQL"]}
                elif stage == 2:
                    reply = {"trfs": ["sql"]} if runner is trf else {"helpfulness": [
                        {"example_id": n, "score": n, "reason": sentence} for n in (1, 2)]}
                else:
                    reply = {"annotated_sentence": sentence.replace("SQL", "<skill>SQL</skill>")}
                return {"content": json.dumps(reply), "usage": {"total_tokens": 7}}

        args = runner.parse_args(["--run-id", "base", *flags, *extra])
        return runner.run(args, client_factory=lambda **_: Client(), progress=progress)

    return runner, root, run, calls


def test_baseline_rejects_versioned_annotation_config_before_writing(baseline, tmp_path):
    _, root, run, calls = baseline
    path = tmp_path / "config/self_annotator_qwen.json"
    config = load_config(fixture.PROJECT_ROOT / "config/self_annotator_qwen.json")
    config["prompt"]["version"] = "retired"
    fixture.write_json(path, config)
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
    assert len(calls) == 12 and len(stored) == 4
    assert not (root / "checkpoint_updates.jsonl").exists()
    assert writes == Counter({"records.json": 1, "manifest.json": 2, "summary.json": 1,
                              **{name: 1 for name in RESULT_FILE_NAMES}})
    for name in RESULT_FILE_NAMES:
        assert [r["idx"] for r in read_jsonl(root / name)] == [1, 2, 3, 4]
    manifest = load_json(root / "manifest.json")
    assert manifest["summary"] == load_json(root / "summary.json")
    assert manifest["performance"]["checkpoint_writes"] == 4
    assert manifest["performance"]["checkpoint_seconds"] >= 0
    assert manifest["summary"]["usage_all_attempts"]["total_tokens"] == 84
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
    assert len(calls) == 6 and not (root / "summary.json").exists()
    prefix = path.read_bytes().splitlines(keepends=True)[0]
    calls.clear()
    result = run("--resume", "--workers", "2")
    first_missing = 3 if stop in ("after", "no_newline") else 2
    assert sorted(calls) == [(i, j) for i in range(first_missing, 5) for j in (1, 2, 3)]
    assert path.read_bytes().startswith(prefix) and path.read_bytes().endswith(b"\n")
    assert sorted(r["idx"] for r in read_jsonl(path)) == [1, 2, 3, 4]
    assert result["attempt_records"] == 4 and result["usage_all_attempts"]["total_tokens"] == 84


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
    assert summary["attempt_records"] == 2 and summary["successful_stage_calls"] == 4
    assert load_json(root / "manifest.json")["summary"] == summary
    calls.clear()
    result = run("--resume")
    assert calls == [(i, j) for i in (1, 3, 4) for j in (1, 2, 3)]
    assert [r["idx"] for r in read_jsonl(root / "attempts.jsonl")] == [1, 2, 1, 3, 4]
    assert result["statuses"] == {"complete": 4}
    assert result["attempt_records"] == 5 and result["usage_all_attempts"]["total_tokens"] == 91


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


def test_resume_checks_content_before_repairing_interrupted_log(baseline, monkeypatch):
    runner, root, run, calls = baseline
    run()
    log = root / "attempts.jsonl"
    with log.open("ab") as stream:
        stream.write(b'{"idx":')
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    calls.clear()
    with pytest.raises(FileExistsError):
        run()
    monkeypatch.setattr(runner, "template_material", lambda records: ["changed"])
    with pytest.raises(ValueError, match="new run-id"):
        run("--resume")
    assert not calls
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_baseline_records_have_explicit_branch_and_no_prompt_labels(baseline):
    runner, root, run, _ = baseline
    run()
    manifest = load_json(root / "manifest.json")
    assert manifest["mode"] == "inference"
    assert manifest["branch"] == runner.__package__.removesuffix("_inference")
    assert manifest["provider"]["resolved"] == "qwen"
    for name in ("manifest.json", "prompts/records.json", *RESULT_FILE_NAMES):
        assert "prompt_version" not in (root / name).read_text(encoding="utf-8")
    assert not (root / "results.jsonl").exists()


@pytest.mark.parametrize("damage", ["missing", "branch", "run_id", "prompt_sha256", "spans", "parsed", "manifest", "prompt_version"])
def test_foreign_attempts_refused_before_repair(baseline, damage):
    _, root, run, calls = baseline
    run()
    log = root / "attempts.jsonl"
    rows = read_jsonl(log)
    if damage == "manifest":
        path = root / "manifest.json"
        io_utils.atomic_write_json(path, {**load_json(path), "prompt_version": "obsolete"})
    elif damage == "missing":
        for key in ("branch", "run_id", "prompt_sha256"):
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
    assert len(calls) == 12


def test_dynamic_layout_uses_only_actual_examples(baseline, monkeypatch):
    from helpfulness_inference import core
    module, root, run, calls = baseline
    run(fail=(1, 3))
    if module is trf:
        from trf_inference import core as trf_core
        render_trf = trf_core.build_prompts
        monkeypatch.setattr(trf_core, "build_prompts",
                            lambda q, e: {**render_trf(q, e), "stage3": "changed"})
        with pytest.raises(ValueError, match="new run-id"):
            run("--resume")
        assert len(calls) == 12
        return
    render = core.build_stage3_prompt
    def changed(q, e, stage2=None):
        text = render(q, e, stage2)
        if stage2 and len(e["demonstrations"]) > 1:
            return text + " additional dynamic guidance"
        return text
    monkeypatch.setattr(core, "build_stage3_prompt", changed)
    with pytest.raises(ValueError, match="new run-id"):
        run("--resume")
    assert len(calls) == 12
    monkeypatch.setattr(core, "build_stage3_prompt",
                        lambda q, e, stage2=None: render(q, e, stage2) if e["demonstrations"] else "unused")
    assert run("--resume")["statuses"] == {"complete": 4}


def test_rejects_retired_metadata_inside_settings(baseline):
    _, root, run, calls = baseline
    run()
    path = root / "manifest.json"
    manifest = load_json(path)
    manifest["settings"]["prompt_version"] = "retired"
    io_utils.atomic_write_json(path, manifest)
    with pytest.raises(ValueError, match="Incompatible"):
        run("--resume")
    assert load_json(path) == manifest and len(calls) == 12


@pytest.mark.parametrize("baseline", [helpfulness], indirect=True)
@pytest.mark.parametrize("damage", ["missing", "ratings", "failed_call"])
def test_actual_dynamic_stage_must_match_ratings(baseline, damage):
    _, root, run, calls = baseline
    run(fail=(1, 3) if damage == "failed_call" else None)
    log = root / "attempts.jsonl"
    rows = read_jsonl(log)
    if damage == "ratings":
        rows[0]["responses"]["stage2"]["content"] = '{"helpfulness":[]}'
    else:
        rows[0]["stage3_prompt"] = None
    # Keep the envelope valid so this exercises reconstruction of the dynamic prompt.
    rows[0].pop("checkpoint_sha256")
    rows[0] = bind_checkpoint(rows[0], load_json(root / "manifest.json")["config_sha256"])
    io_utils.atomic_write_jsonl(log, rows)
    with pytest.raises(ValueError, match="Invalid attempt"):
        run("--resume")
    assert len(calls) == 12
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
    assert len(calls) == 12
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
    assert len(calls) == 12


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
    assert len(calls) == 12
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
                    {"has_skill": True, "skills": ["SQL"]} if len(messages) == 1
                    else ({"trfs": ["sql"]} if module is trf else {"helpfulness": [
                        {"example_id": n, "score": n, "reason": "Use SQL 2"} for n in (1, 2)]})
                    if len(messages) == 3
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
