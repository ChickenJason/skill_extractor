"""End-to-end baseline persistence, with real three-stage parsing and offline clients."""

from collections import Counter
import json
import signal

import pytest

from tests import test_trf_inference as fixture
from common import io_utils
from common.inference_outputs import RESULT_FILE_NAMES
from common.io_utils import load_json, read_jsonl
from helpfulness_inference import runner as helpfulness
from trf_inference import runner as trf


@pytest.fixture(params=[trf, helpfulness], ids=["trf", "helpfulness"])
def baseline(request, tmp_path, monkeypatch):
    runner = request.param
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
    config = load_json(fixture.PROJECT_ROOT / "config/self_annotator_qwen.json")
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
    monkeypatch.setattr(runner, "template_material", lambda: ["changed"])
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
