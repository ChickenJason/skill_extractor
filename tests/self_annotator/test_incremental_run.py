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

from common import io_utils, run_contract
from self_annotator.config import load_config
from common.qwen_client import QwenRequestError
from self_annotator import (
    ask_qwen, consensus, generate_prompts, parse_answers, records, runner, selection, validator,
)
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
            raise QwenRequestError("interrupted", attempts=1, retriable=True)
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
    config.pop("aggregation")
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


@pytest.mark.parametrize("entry", ["validate-only", "resume-validate", "standalone"])
def test_s09_published_validation_replays_once_and_recomputes_evidence(job, tmp_path, monkeypatch, entry):
    run, root, client = job
    result = run()
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()}
    replay = records.AttemptLog.replay
    replays = []

    def read_only(journal, *, repair=False):
        replays.append(repair)
        return replay(journal, repair=repair)

    monkeypatch.setattr(records.AttemptLog, "replay", read_only)
    basic = spy(monkeypatch, run_contract, "check_annotation")
    checks = spy(monkeypatch, records, "verify_publication")
    scans = spy(monkeypatch, runner, "_file_stamps")
    hashes = spy(monkeypatch, records, "sha256_file")
    aggregates = spy(monkeypatch, validator, "aggregate_records")
    monkeypatch.setattr(io_utils, "_atomic_write", lambda *_: pytest.fail("unexpected write"))
    monkeypatch.setattr(ask_qwen, "require_credentials", lambda *_: pytest.fail("unexpected request"))
    if entry == "standalone":
        assert validate(tmp_path / "config.json", "trial") == result
    else:
        args = ["--validate-only"] + (["--resume"] if entry == "resume-validate" else [])
        assert run(*args) == {"status": "validated", "records": 3}
    assert replays == [False] and basic.call_count == checks.call_count == aggregates.call_count == 1
    scans.assert_not_called()
    assert [c.args[0].name for c in hashes.call_args_list if c.args[0].parent == root / "raw"] == [
        "sample_attempts.jsonl", "responses.jsonl",
    ]
    assert len(client.calls) == 15
    assert before == {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in root.rglob("*") if p.is_file()}


def test_versionless_publication_and_reaggregation_keep_run_identity(job, tmp_path):
    from self_annotator.reaggregate import reaggregate_run

    run, root, client = job
    result = run()
    defaults = io_utils.load_json(ROOT / "config/annotation_defaults.json")
    assert set(defaults) == {"module", "model", "generation", "output"}
    assert defaults["module"] == "self_annotator"
    config = load_config(tmp_path / "config.json")
    assert set(config) == {"module", "model", "generation", "output", "provider", "prompt", "aggregation"}
    published = io_utils.load_json(root / "manifest.json")
    derived = reaggregate_run(source_root=root, run_id="derived", config=config)
    assert published["postprocessing"] == {
        "vote_basis": consensus.VOTE_BASIS,
        "responses": {str(row["idx"]): io_utils.sha256_json(row)
                      for row in io_utils.read_jsonl(root / "raw/responses.jsonl")},
        "summary_sha256": io_utils.sha256_file(root / "selected/summary.json"),
    }
    assert "postprocessing" not in derived
    assert result == {
        "run_id": "trial", "status": "valid", "records": 3, "formal": 3,
        "dataset_id": published["settings"]["dataset_id"],
    }
    for manifest in (published, derived):
        current = root.parent / manifest["run_id"]
        assert {"cache_sha256", "parsed_sha256", "consensus_sha256", "aggregation_audit_sha256",
                "audit_sha256", "decisions_sha256", "annotations_sha256"}.isdisjoint(manifest)
        assert manifest["results_sha256"] == {name: io_utils.sha256_file(current / name) for name in ARTIFACTS}
        assert "schema_version" not in manifest and "offline_reaggregation" not in manifest
        assert manifest["run_kind"] == ("online" if manifest is published else "offline_reaggregation")
        assert manifest["config_sha256"] == run_contract.checkpoint_identity(manifest)
        assert {"parser", "annotation_schema", "sampling_schema", "consensus_schema"}.isdisjoint(manifest["settings"])
        assert all("parser_version" not in item for item in io_utils.read_jsonl(current / "parsed/samples.jsonl"))
        formal = io_utils.load_json(current / "selected/annotations.json")
        decisions = io_utils.read_jsonl(current / "selected/decisions.jsonl")
        assert formal and decisions and all("schema_version" not in row for row in formal + decisions)
        summary = io_utils.load_json(current / "selected/summary.json")
        assert summary.pop("updated_at")
        assert {"annotation_schema", "consensus_schema"}.isdisjoint(summary)
        assert summary == selection.summary_fields(formal, decisions)
        assert validate(tmp_path / "config.json", manifest["run_id"]) == {
            **result, "run_id": manifest["run_id"],
        }
    assert len(client.calls) == 15


def test_annotation_run_kinds_reject_extra_fields_after_rehashing(job, tmp_path):
    from self_annotator.reaggregate import reaggregate_run

    from tests.run_fixtures import with_extra_field

    run, root, _ = job
    run()
    config_path = tmp_path / "config.json"
    derived = reaggregate_run(source_root=root, run_id="derived", config=load_config(config_path))
    for original in (derived, io_utils.load_json(root / "manifest.json")):
        path = root.parent / original["run_id"] / "manifest.json"
        for layer in ((), ("settings",)):
            for field in ("offline_reaggregation", "schema_version", "template_sha256", "future",
                          "cache_sha256", "decisions_sha256"):
                invalid = with_extra_field(original, layer, field)
                with pytest.raises(ValueError, match=field):
                    records.verify_publication(invalid)
                io_utils.atomic_write_json(path, invalid)
                with pytest.raises(ValueError, match=field):
                    validate(config_path, original["run_id"])


def test_unpublished_manifest_accepts_partial_results_and_checks_retained_cache(job):
    run, root, _ = job
    run()
    manifest = io_utils.load_json(root / "manifest.json")
    name = "selected/annotations.json"
    manifest.update(status="running", publication_status="postprocessing",
                    results_sha256={name: manifest["results_sha256"][name]})
    assert records.check_resume_manifest(manifest) is manifest
    manifest["postprocessing"]["responses"] = {1: "a" * 64}
    with pytest.raises(ValueError, match="Invalid postprocessing cache"):
        records.check_resume_manifest(manifest)
    manifest.pop("postprocessing")
    assert records.check_resume_manifest(manifest) is manifest
    manifest["results_sha256"]["unrelated.jsonl"] = "a" * 64
    with pytest.raises(ValueError, match="Invalid results_sha256"):
        records.check_resume_manifest(manifest)


@pytest.mark.parametrize("field,value", [
    ("consensus_schema", "skill-span-exact-first-v2"), ("annotation_schema", "skill-inline-span-v1"),
    ("sampling_schema", "slot-attempts-v1"), ("parser", "inline-parser-v5.1"),
])
def test_retired_annotation_settings_fail_with_valid_identity(job, tmp_path, field, value):
    from common.provenance import annotation_origin
    from self_annotator.reaggregate import reaggregate_run

    run, root, client = job
    run()
    path = root / "manifest.json"
    manifest = io_utils.load_json(path)
    records.verify_publication(manifest)
    manifest["settings"][field] = value
    manifest["config_sha256"] = run_contract.checkpoint_identity(manifest)
    io_utils.atomic_write_json(path, manifest)
    for check in (run_contract.check_annotation, records.verify_publication, annotation_origin):
        with pytest.raises(ValueError, match=field):
            check(manifest)
    config_path = tmp_path / "config.json"
    with pytest.raises(ValueError, match=field):
        validate(config_path, "trial")
    with pytest.raises(ValueError, match=field):
        annotation_source(root / "selected/decisions.jsonl")
    with pytest.raises(ValueError, match=field):
        run("--resume")
    with pytest.raises(ValueError, match=field):
        reaggregate_run(source_root=root, run_id="derived", config=load_config(config_path))
    assert not (root.parent / "derived").exists() and len(client.calls) == 15
    assert io_utils.load_json(path) == manifest


@pytest.mark.parametrize("name,field,value,message", [
    ("parsed/samples.jsonl", "parser_version", "inline-parser-v5.1", "parsed sample fields"),
    ("selected/decisions.jsonl", "schema_version", "demonstration-record-v1", "selected decision"),
    ("selected/annotations.json", "schema_version", "skill-annotation-record-v1", "Formal annotations"),
    ("selected/summary.json", "annotation_schema", "skill-inline-span-v1", "selected summary"),
    ("selected/summary.json", "consensus_schema", "skill-span-exact-first-v2", "selected summary"),
])
def test_retired_artifact_fields_rejected_with_matching_digests(job, tmp_path, name, field, value, message):
    from self_annotator.reaggregate import reaggregate_run

    run, root, _ = job
    run()
    config_path = tmp_path / "config.json"
    manifest = reaggregate_run(source_root=root, run_id="derived", config=load_config(config_path))
    derived = root.parent / "derived"
    path = derived / name
    is_jsonl = path.suffix == ".jsonl"
    data = io_utils.read_jsonl(path) if is_jsonl else io_utils.load_json(path)
    item = data[0] if isinstance(data, list) else data
    item[field] = value
    write = io_utils.atomic_write_jsonl if is_jsonl else io_utils.atomic_write_json
    write(path, data)
    if name in ARTIFACTS:
        manifest["results_sha256"][name] = io_utils.sha256_file(path)
    io_utils.atomic_write_json(derived / "manifest.json", manifest)
    records.verify_publication(manifest)
    with pytest.raises(ValueError, match=message):
        validate(config_path, "derived")


def test_derived_publication_and_each_disk_replay_vote_once_per_sentence(job, tmp_path, monkeypatch):
    from self_annotator import reaggregate

    run, root, client = job
    config_path = tmp_path / "config.json"
    config = load_config(config_path)
    votes = spy(monkeypatch, consensus, "aggregate_consensus")
    replay = spy(monkeypatch, validator, "aggregate_records")
    counts = {}

    def check_calls(stage, *, disk_replay):
        counts[stage] = [call.kwargs["idx"] for call in votes.call_args_list]
        assert counts[stage] == [1, 2, 3]
        assert replay.call_count == int(disk_replay)
        votes.reset_mock()
        replay.reset_mock()

    run()
    check_calls("online", disk_replay=False)
    source = io_utils.load_json(root / "manifest.json")
    verify = spy(monkeypatch, reaggregate, "verify_publication")
    reference = spy(monkeypatch, reaggregate, "check_reference")
    derived = reaggregate.reaggregate_run(source_root=root, run_id="derived", config=config)
    check_calls("publish", disk_replay=False)
    paths = io_utils.build_self_annotation_run_paths(tmp_path, config["output"], "derived")
    assert [call.args[0]["run_id"] for call in verify.call_args_list] == ["trial", "derived"]
    reference.assert_called_once_with(paths, derived)
    assert source["results_sha256"] == derived["results_sha256"]
    for name in ARTIFACTS:
        assert (root / name).read_bytes() == (paths.root / name).read_bytes()
    expected = validate(config_path, "derived")
    check_calls("validate", disk_replay=True)
    assert validator.validate_outputs(paths, derived) == expected
    check_calls("validate_outputs", disk_replay=True)
    assert reaggregate.repair_derived(config_path=config_path, run_id="derived") == expected
    check_calls("repair_intact", disk_replay=True)
    (paths.aggregated / "consensus.jsonl").unlink()
    assert reaggregate.repair_derived(config_path=config_path, run_id="derived") == expected
    check_calls("repair_missing", disk_replay=True)
    assert (paths.aggregated / "consensus.jsonl").read_bytes() == (root / "aggregated/consensus.jsonl").read_bytes()
    assert len(client.calls) == 15


@pytest.mark.parametrize("fault,message", [
    ("parsed/samples.jsonl", "Written samples.jsonl"),
    ("late_parsed", "Parsed samples.jsonl changed"),
    ("aggregated/consensus.jsonl", "aggregated/consensus.jsonl"),
    ("aggregated/aggregation_audit.jsonl", "aggregated/aggregation_audit.jsonl"),
    ("aggregated/uncertainty_audit.jsonl", "aggregated/uncertainty_audit.jsonl"),
    ("selected/annotations.json", "Formal annotations differ"),
    ("raw/source_reference.json", "reference differs from manifest"),
    ("reference_path", "reference differs from source"),
    ("source_before", "Source files changed"),
    ("source_after", "Source files changed"),
])
def test_derived_publication_rejects_corruption_before_consumption(job, tmp_path, monkeypatch, fault, message):
    from self_annotator import reaggregate

    run, root, client = job
    run()
    target = root.parent / "broken"
    write = io_utils._atomic_write
    injected = []

    def corrupt(path, text):
        write(path, text)
        if fault in ("source_before", "late_parsed") and path == target / "selected/summary.json":
            path = root / "raw/responses.jsonl" if fault == "source_before" else target / "parsed/samples.jsonl"
        elif fault == "source_after" and path == target / "manifest.json" and json.loads(text)["publication_status"] == "published":
            path = root / "manifest.json"
        elif fault == "reference_path" and path == target / "raw/source_reference.json":
            write(path, json.dumps({**json.loads(text), "source_run_root": "unrelated"}))
            injected.append(path)
            return
        elif path != target / fault:
            return
        elif fault == "raw/source_reference.json":
            write(path, json.dumps({**json.loads(text), "source_record_count": 999}))
            injected.append(path)
            return
        elif fault == "selected/annotations.json":
            rows = json.loads(text)
            rows[0]["sentence"] = "unexpected"
            write(path, json.dumps(rows))
            injected.append(path)
            return
        # Keep the JSON valid and semantically identical. Only a trusted digest can detect this.
        write(path, " " + path.read_text(encoding="utf-8"))
        injected.append(path)

    monkeypatch.setattr(io_utils, "_atomic_write", corrupt)
    error = RuntimeError if fault.startswith("source_") else ValueError
    with pytest.raises(error, match=message):
        reaggregate.reaggregate_run(source_root=root, run_id="broken", config=load_config(tmp_path / "config.json"))
    assert len(injected) == 1
    saved = io_utils.load_json(target / "manifest.json")
    assert saved["status"] == "failed" and saved["publication_status"] == "postprocessing"
    assert saved["error"]["type"] == error.__name__
    with pytest.raises(ValueError, match="Missing published self-annotation evidence"):
        annotation_source(target / "selected/decisions.jsonl")
    with pytest.raises(ValueError, match="Missing published self-annotation evidence"):
        validate(tmp_path / "config.json", "broken")
    assert len(client.calls) == 15


def test_publication_is_reproducible_and_rejects_tampering(job, tmp_path):
    from self_annotator.reaggregate import reaggregate_run

    run, root, client = job
    config = load_config(tmp_path / "config.json")
    result = run()
    assert validate(tmp_path / "config.json", "trial") == result
    manifest = io_utils.load_json(root / "manifest.json")
    assert manifest["settings"]["aggregation"] == config["aggregation"]
    assert run("--resume") == result
    config["model"]["name"] = "unrelated"
    derived = reaggregate_run(source_root=root, run_id="replay", config=config)
    assert derived["source_unchanged"] and not derived["network_called"]
    assert derived["settings"]["model"] == manifest["settings"]["model"]
    assert validate(tmp_path / "config.json", "replay")["formal"] == 3
    assert manifest["results_sha256"] == derived["results_sha256"]
    audit = root / "aggregated/aggregation_audit.jsonl"
    evidence = io_utils.read_jsonl(audit)
    evidence[0]["weighting_applied"] = True
    io_utils.atomic_write_jsonl(audit, evidence)
    for action in (lambda: validate(tmp_path / "config.json", "trial"), lambda: run("--resume")):
        with pytest.raises(ValueError):
            action()
    assert len(client.calls) == 15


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
    result = run()
    assert len(client.calls) == 15 and result["records"] == 3
    assert schema.call_count == validate_id.call_count == ask_qwen.require_credentials.call_count == 1
    assert list(root.rglob("summary.json")) == [root / "selected/summary.json"]
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    renamed = (tmp_path / "template.txt").rename(tmp_path / "renamed.txt")
    config = io_utils.load_json(tmp_path / "config.json")
    config["prompt"]["template"] = str(renamed)
    io_utils.atomic_write_json(tmp_path / "config.json", config)
    for mod, name in [(runner, "validate_records"),
                      (parse_answers, "parse_raw_records"), (consensus, "aggregate_records"),
                      (selection, "select_annotations"), (runner, "_validate_artifacts"),
                      (runner, "_validate_files"), (validator, "aggregate_records"),
                      (runner, "_publish"), (io_utils, "_atomic_write")]:
        monkeypatch.setattr(mod, name, lambda *a, **kw: pytest.fail("unexpected replay"))
    reads = spy(monkeypatch, runner, "load_json")
    assert run("--resume") == result
    reads.assert_any_call(root / "selected/summary.json")
    assert schema.call_count == validate_id.call_count == 2
    assert ask_qwen.require_credentials.call_count == 1
    assert before == {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    renamed.write_text("Changed <sentence_json>", encoding="utf-8")
    assert run("--resume") == result
    assert len(client.calls) == 15
    assert before == {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


def test_resume_rejects_legacy_summary_stamps_without_rewriting_files(job):
    run, root, client = job
    result = run()
    manifest = io_utils.load_json(root / "manifest.json")
    stamps = runner._expected_stamps(manifest)
    assert set(stamps) == {*ARTIFACTS, "raw/responses.jsonl", "raw/sample_attempts.jsonl", "selected/summary.json"}
    legacy = [f"{stage}/summary.json" for stage in ("raw", "parsed", "aggregated")]
    for name in legacy:
        (root / name).write_bytes(b"{}")
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    assert run("--resume") == result
    assert before == {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    manifest["postprocessing"]["files"] = {name: [2, 1] for name in legacy}
    io_utils.atomic_write_json(root / "manifest.json", manifest)
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="cache"):
        run("--resume")
    assert len(client.calls) == 15
    assert before == {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}


def test_online_summary_requires_both_digest_and_matching_counts(job, tmp_path):
    run, root, client = job
    run()
    path = root / "selected/summary.json"
    summary = io_utils.load_json(path)
    summary["formal_annotations"] -= 1
    io_utils.atomic_write_json(path, summary)
    with pytest.raises(ValueError, match="File differs from the published run: summary.json"):
        validate(tmp_path / "config.json", "trial")
    with pytest.raises(ValueError, match="File differs from the published run"):
        run("--resume")
    manifest = io_utils.load_json(root / "manifest.json")
    manifest["postprocessing"]["summary_sha256"] = io_utils.sha256_file(path)
    io_utils.atomic_write_json(root / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Formal annotation count differs from selected summary"):
        validate(tmp_path / "config.json", "trial")
    assert len(client.calls) == 15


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
    assert client.calls[15:] == ["Write SQL."]
    attempts = io_utils.read_jsonl(root / "raw/responses.jsonl")
    assert attempts[2]["prompt"] != rows[0]["prompt"]
    assert attempts[0]["prompt"] == rows[1]["prompt"]
    derived = reaggregate_run(
        source_root=root, run_id="replay", config=load_config(tmp_path / "config.json")
    )
    assert derived["status"] == "completed" and len(client.calls) == 16
    assert {"template_sha256", "prompts_sha256"}.isdisjoint(derived)


def test_resume_rejects_old_prompt_metadata_before_writing(job, tmp_path):
    run, root, client = job
    client.fail = {6}
    run()
    path = root / "manifest.json"
    manifest = io_utils.load_json(path)
    settings = manifest["settings"]
    manifest["template_sha256"] = settings["template_sha256"] = "a" * 64
    manifest["prompts_sha256"] = settings["prompt_input_sha256"] = "b" * 64
    manifest["config_sha256"] = ask_qwen.checkpoint_identity(manifest)
    io_utils.atomic_write_json(path, manifest)
    for mode in ("--resume", "--validate-only"):
        with pytest.raises(ValueError, match="Incompatible"):
            run(mode)
    assert io_utils.load_json(path) == manifest and len(client.calls) == 15


def test_resume_still_checks_sentence_identity(job):
    run, root, client = job
    run()
    path = root / "prompts/records.json"
    rows = io_utils.load_json(path)
    rows[0]["sentence"] = "Different sentence."
    io_utils.atomic_write_json(path, rows)
    with pytest.raises(ValueError, match="configuration|Source sentences"):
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
    assert votes(root) == (3, 3, 3, "negative")
    reaggregate_run(source_root=root, run_id="regroup", config=load_config(tmp_path / "config.json"))
    assert votes(root.parent / "regroup") == (3, 3, 3, "negative")
    assert len(client.calls) == 15

    run("--resume")
    assert votes(root) == (3, 3, 3, "negative")
    reaggregate_run(source_root=root, run_id="mixed", config=load_config(tmp_path / "config.json"))
    assert votes(root.parent / "mixed") == votes(root)
    run("--resume")
    assert votes(root) == (4, 4, 4, "negative")
    assert client.calls[15:] == ["No skill."] * 3
    run("--resume")
    assert len(client.calls) == 18


@pytest.mark.parametrize("limit", ["1", "3"])
def test_s13_one_rules_snapshot_per_annotation_operation(job, tmp_path, monkeypatch, limit):
    from common.consensus import config as rules
    from self_annotator.reaggregate import reaggregate_run

    run, root, client = job
    config_path = tmp_path / "config.json"
    config = load_config(config_path)
    path = tmp_path / "consensus.json"
    current = rules.load_consensus_config()
    io_utils.atomic_write_json(path, current)
    monkeypatch.setattr(rules, "CONFIG", path)
    reads = spy(monkeypatch, rules, "load_consensus_config")
    prepare = spy(monkeypatch, rules, "_prepare_rules")
    run("--limit", limit)
    assert reads.call_count == prepare.call_count == 1
    validate(config_path, "trial")
    assert reads.call_count == prepare.call_count == 2
    reaggregate_run(source_root=root, run_id="derived", config=config)
    assert reads.call_count == prepare.call_count == 3
    current["aggregation"]["cluster_iou"] = 0.11
    io_utils.atomic_write_json(path, current)
    with pytest.raises(ValueError, match="Consensus"):
        run("--resume")
    assert reads.call_count == prepare.call_count == 4
    assert len(client.calls) == 5 * int(limit)


def test_s12_require_requested_run_id_and_online_source(job, tmp_path):
    from self_annotator.reaggregate import reaggregate_run

    run, root, client = job
    run()
    config_path = tmp_path / "config.json"
    config = load_config(config_path)
    reaggregate_run(source_root=root, run_id="derived", config=config)
    derived = root.parent / "derived"
    shutil.copyfile(root / "raw/responses.jsonl", derived / "raw/responses.jsonl")
    with pytest.raises(ValueError, match="online source"):
        reaggregate_run(source_root=derived, run_id="second", config=config)
    assert not (root.parent / "second").exists()

    moved = root.rename(root.parent / "other")
    before = (moved / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="Run ID"):
        validate(config_path, "other")
    with pytest.raises(ValueError, match="original self-annotation run"):
        run("--resume", run_id="other")
    assert len(client.calls) == 15 and (moved / "manifest.json").read_bytes() == before


def test_s12_each_unchanged_manifest_checked_once(job, tmp_path, monkeypatch):
    from self_annotator import reaggregate

    run, root, client = job
    result = run()
    config_path = tmp_path / "config.json"
    checks = spy(monkeypatch, run_contract, "check_annotation")
    assert run("--resume") == result
    annotation_source(root / "selected/decisions.jsonl")
    reaggregate.reaggregate_run(source_root=root, run_id="derived", config=load_config(config_path))
    reaggregate.repair_derived(config_path=config_path, run_id="derived")
    assert [call.args[0]["run_id"] for call in checks.call_args_list] == [
        "trial", "trial", "trial", "derived", "derived",
    ]
    assert len(client.calls) == 15


@pytest.mark.parametrize("fault", [
    "postprocessing", "empty_cache", "responses", "aggregated/aggregation_audit.jsonl", "publication_status",
    "samples", "generation", "status", "summary_digest", "cache_run_id", "response_digest", "response_count",
    "results_sha256", "raw_sha256", "attempts_sha256", "vote_basis", "summary_in_results",
    "bad_results_type", "bad_result_digest",
])
def test_s12_invalid_publication_fails_at_every_entry(job, tmp_path, fault):
    from self_annotator.reaggregate import reaggregate_run

    run, root, client = job
    run()
    config_path = tmp_path / "config.json"
    path = root / "manifest.json"
    manifest = io_utils.load_json(path)
    if fault in ("samples", "generation"):
        if fault == "samples":
            manifest["settings"]["generation"]["samples"] = 4
        else:
            manifest["settings"]["generation"] = None
        manifest["config_sha256"] = run_contract.checkpoint_identity(manifest)
    elif fault in ARTIFACTS:
        manifest["results_sha256"].pop(fault)
    elif fault == "summary_in_results":
        manifest["results_sha256"]["selected/summary.json"] = manifest["postprocessing"]["summary_sha256"]
    elif fault == "bad_results_type":
        manifest["results_sha256"] = list(ARTIFACTS)
    elif fault == "bad_result_digest":
        manifest["results_sha256"]["selected/annotations.json"] = "invalid"
    elif fault == "empty_cache":
        manifest["postprocessing"] = {}
    elif fault == "summary_digest":
        manifest["postprocessing"]["summary_sha256"] = None
    elif fault == "cache_run_id":
        manifest["postprocessing"]["result"] = {"run_id": "other"}
    elif fault == "vote_basis":
        manifest["postprocessing"]["vote_basis"] = "other"
    elif fault == "response_digest":
        manifest["postprocessing"]["responses"]["1"] = "invalid"
    elif fault == "response_count":
        manifest["postprocessing"]["responses"].pop("1")
    elif fault == "responses":
        manifest["postprocessing"].pop("responses")
    else:
        manifest.pop(fault)
    io_utils.atomic_write_json(path, manifest)
    paths = ask_qwen.build_run_paths(load_config(config_path), "trial")
    for check in (
        lambda: run("--resume"),
        lambda: validate(config_path, "trial"),
        lambda: validator.validate_outputs(paths, manifest),
        lambda: annotation_source(root / "selected/decisions.jsonl"),
        lambda: reaggregate_run(source_root=root, run_id="derived", config=load_config(config_path)),
    ):
        with pytest.raises(ValueError):
            check()
    assert not (root.parent / "derived").exists()
    assert len(client.calls) == 15 and io_utils.load_json(path) == manifest


@pytest.mark.parametrize("key", ["aggregation_output_version", "vote_basis", "aggregation_sha256",
                                 "parser_version", "responses", "summary_sha256", "files", "result", "unexpected"])
def test_reject_old_or_missing_cache(job, key):
    run, root, client = job
    run()
    path = root / "manifest.json"
    manifest = io_utils.load_json(path)
    cache = manifest["postprocessing"]
    if key in {"vote_basis", "responses", "summary_sha256"}:
        cache.pop(key)
    else:
        cache[key] = "inline-parser-v5.1" if key == "parser_version" else 4
    io_utils.atomic_write_json(path, manifest)
    with pytest.raises(ValueError, match="cache"):
        run("--resume")
    assert len(client.calls) == 15 and io_utils.load_json(path) == manifest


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


def test_only_retry_changed_sentence_and_merge_sorted_outputs(job, monkeypatch):
    run, root, client = job
    client.fail = {6, 7, 8}
    assert run()["formal"] == 2
    before = io_utils.read_jsonl(root / "selected/decisions.jsonl")
    assert before[0]["status"] == "abstained"

    parse = spy(monkeypatch, parse_answers, "parse_response_content_detailed")
    aggregate = spy(monkeypatch, consensus, "aggregate_sentence")
    select = spy(monkeypatch, selection, "select_annotations")
    digest = spy(monkeypatch, runner, "sha256_json")
    result = run("--resume")
    assert digest.call_count >= 1
    assert result["formal"] == 3
    assert client.calls[15:] == ["Write SQL."] * 3
    assert aggregate.call_count == select.call_count == 1
    assert parse.call_count == 5
    assert [row["idx"] for row in select.call_args.args[0]] == [1]
    decisions = io_utils.read_jsonl(root / "selected/decisions.jsonl")
    assert [r["idx"] for r in decisions] == [1, 2, 3]
    assert decisions[1:] == before[1:]
    assert decisions[0]["status"] == "accepted"
    assert io_utils.load_json(root / "manifest.json")["summary"]["total_tokens"] == 45
    assert list(root.rglob("summary.json")) == [root / "selected/summary.json"]
    latest = io_utils.read_jsonl(root / "raw/responses.jsonl")
    assert len(latest) == 3
    log = io_utils.read_jsonl(root / "raw/sample_attempts.jsonl")
    assert len(log) == 18
    assert [r["sample_index"] for r in log[15:]] == [0, 1, 2]
    assert io_utils.load_json(root / "manifest.json")["summary"]["total_calls"] == 15
    parsed = parse_answers.parse_raw_records(latest)
    assert io_utils.read_jsonl(root / "parsed/samples.jsonl") == parsed
    cfg = io_utils.load_json(root / "manifest.json")["settings"]["aggregation"]
    for name, rows in zip(("consensus", "aggregation_audit", "uncertainty_audit"),
                          consensus.aggregate_records(parsed, cfg)):
        assert io_utils.read_jsonl(root / f"aggregated/{name}.jsonl") == rows


@pytest.mark.parametrize("target, counts", [
    ("parsed/samples.jsonl", (15, 0, 0)),
    ("selected/summary.json", (0, 0, 0)),
    ("aggregated/aggregation_audit.jsonl", (0, 3, 0)),
    ("aggregated/consensus.jsonl", (0, 3, 0)), ("aggregated/uncertainty_audit.jsonl", (0, 3, 0)),
    ("selected/annotations.json", (0, 0, 1)), ("selected/decisions.jsonl", (0, 0, 1)),
])
def test_missing_output_only_recomputes_affected_stage(job, monkeypatch, target, counts):
    run, root, client = job
    result = run()
    hashes = io_utils.load_json(root / "manifest.json")["results_sha256"]
    path = root / target
    original = path.read_bytes()
    path.unlink()
    calls = [spy(monkeypatch, mod, name) for mod, name in (
        (parse_answers, "parse_response_content_detailed"), (consensus, "aggregate_sentence"),
        (selection, "select_annotations"),
    )]
    assert run("--resume") == result
    assert tuple(fn.call_count for fn in calls) == counts
    assert io_utils.load_json(root / "manifest.json")["results_sha256"] == hashes
    assert len(client.calls) == 15
    assert ask_qwen.require_credentials.call_count == 1
    if target.endswith("/summary.json"):
        actual, expected = io_utils.load_json(path), json.loads(original)
        actual.pop("updated_at")
        expected.pop("updated_at")
        assert actual == expected
    else:
        assert path.read_bytes() == original


def test_reconstruction_must_match_the_published_hashes(job):
    run, root, client = job
    run()
    name = "parsed/samples.jsonl"
    (root / name).unlink()
    path = root / "manifest.json"
    manifest = io_utils.load_json(path)
    manifest["results_sha256"][name] = "0" * 64
    io_utils.atomic_write_json(path, manifest)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Reconstruction differs from published hashes"):
        run("--resume")
    assert len(client.calls) == 15 and path.read_bytes() == before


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
    assert len(client.calls) == 16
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
        patch.setattr(records, "append_jsonl", save)
        result = run("--workers", "2")

    assert len(clients) == len({c.owner for c in clients}) == 2
    assert all(c.closed for c in clients)
    assert sorted(sum((c.calls for c in clients), [])) == sorted(
        ["Use SQL.", "Write SQL.", "No skill."] * 5)
    raw = io_utils.read_jsonl(root / "raw/responses.jsonl")
    assert [r["idx"] for r in raw] == [1, 2, 3]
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
    raw = root / "raw/sample_attempts.jsonl"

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
        if record["idx"] == 3 and (stop != "fail_fast" or record["sample_index"] == 4):
            release.set()
            if stop == "write_error":
                raise OSError("disk full")
        io_utils.append_jsonl(path, record)

    def progress(message, *args):
        if stop == "interrupt" and "status=" in message:
            raise KeyboardInterrupt()

    with monkeypatch.context() as patch:
        patch.setattr(ask_qwen, "QwenClient", WorkerClient)
        patch.setattr(records, "append_jsonl", save)
        patch.setattr(ask_qwen.logger, "info", progress)
        expected = {"interrupt": KeyboardInterrupt, "fail_fast": RuntimeError, "write_error": OSError}
        with pytest.raises(expected[stop]):
            run("--workers", "2", "--fail-fast")

    rows = io_utils.read_jsonl(raw)
    if stop == "fail_fast":
        assert len(rows) == 10 and sum(r["sample"]["status"] == "failed" for r in rows) == 1
    if stop == "write_error":
        assert not rows
    original = raw.read_bytes() if raw.exists() else b""
    assert run("--resume", "--workers", "1")["formal"] == 3
    assert raw.read_bytes().startswith(original)
    assert len(resumed.calls) == 15 - sum(r["sample"]["status"] == "ok" for r in rows)
    manifest = io_utils.load_json(root / "manifest.json")
    assert manifest["status"] == "completed" and manifest["summary"]["total_calls"] == 15
    assert manifest["performance"]["workers"] == 1
    assert manifest["performance"]["completed_tasks"] == len(set(resumed.calls))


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
    assert sorted(client.calls[10:]) == ["No skill."] * 5 + ["Write SQL."]
    stats = io_utils.load_json(root / "manifest.json")["performance"]
    assert (stats["workers"], stats["completed_tasks"], stats["total_tokens"]) == (4, 2, 18)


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
        result = subprocess.run([*command, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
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
    with pytest.raises(ValueError, match="responses.jsonl"):
        run("--resume")
    assert len(client.calls) == 15


@pytest.mark.parametrize("stage", ["before_aggregation", "last_slot"])
def test_first_resume_without_cache_publishes_once_without_credentials(job, monkeypatch, stage):
    run, root, client = job
    with monkeypatch.context() as stop:
        if stage == "before_aggregation":
            stop.setattr(consensus, "aggregate_records", Mock(side_effect=OSError("stop")))
        else:
            client.fail = {15}
            stop.setattr(ask_qwen, "atomic_write_jsonl", Mock(side_effect=OSError("stop")))
        with pytest.raises(OSError):
            run()
    with pytest.raises(ValueError):
        annotation_source(root / "selected/decisions.jsonl")
    monkeypatch.setattr(ask_qwen, "require_credentials", lambda *_: pytest.fail("online"))
    assert run("--resume")["formal"] == 3
    assert len(client.calls) == 15


def test_failed_publication_recovers_without_resampling(job, monkeypatch):
    run, root, client = job
    client.fail = {6, 7, 8}
    run()
    with monkeypatch.context() as stop:
        stop.setattr(selection, "write_selection_outputs", Mock(side_effect=OSError("disk failure")))
        with pytest.raises(OSError, match="disk failure"):
            run("--resume")
    assert len(client.calls) == 18
    assert run("--resume")["formal"] == 3
    assert len(client.calls) == 18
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
    with pytest.raises(ValueError, match="min_valid_samples"):
        ask_qwen.validate_config(config)


def test_raw_metadata_is_bound_for_resume_and_reaggregation(job, tmp_path):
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

    with pytest.raises(ValueError, match="responses.jsonl"):
        run("--resume")
    with pytest.raises(ValueError, match="responses.jsonl"):
        reaggregate_run(source_root=root, run_id="regroup", config=load_config(tmp_path / "config.json"))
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
        reaggregate_run(source_root=root, run_id="regroup", config=load_config(config))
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
        records.AttemptLog(root.parent / "other", io_utils.load_json(root / "manifest.json"),
                           io_utils.load_json(root / "prompts/records.json")).replay()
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
    with pytest.raises(ValueError, match="responses.jsonl"):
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
    with pytest.raises(ValueError, match="responses.jsonl"):
        reaggregate_run(source_root=root, run_id="truncated-replay",
                        config=load_config(tmp_path / "config.json"))
    assert parsed.read_bytes() == before
    assert not (root.parent / "truncated-replay").exists()


@pytest.mark.parametrize("replacement", ["null", "sentence", "same_size", "boolean"])
def test_formal_annotations_are_bound_to_decisions_and_reject_tampering(job, tmp_path, replacement):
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
    with pytest.raises(ValueError, match="File differs from the published run"):
        run("--resume")
    manifest = io_utils.load_json(root / "manifest.json")
    manifest["results_sha256"]["selected/annotations.json"] = io_utils.sha256_file(path)
    io_utils.atomic_write_json(root / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Formal annotations differ from selected decisions"):
        validate(tmp_path / "config.json", "trial")
    assert len(client.calls) == 15 and path.read_bytes() != original


@pytest.mark.parametrize("name", ARTIFACTS)
@pytest.mark.parametrize("damage", ["missing", "wrong"])
def test_resume_checks_every_cached_publication(job, tmp_path, name, damage):
    run, root, client = job
    run()
    path = root / "manifest.json"
    manifest = io_utils.load_json(path)
    hashes = manifest["results_sha256"]
    if damage == "wrong":
        hashes[name] = "0" * 64
    else:
        hashes.pop(name)
    io_utils.atomic_write_json(path, manifest)
    message = ("File differs from the published run" if damage == "wrong"
               else "Missing published self-annotation evidence")
    with pytest.raises(ValueError, match=message):
        run("--resume")
    assert io_utils.load_json(path) == manifest and len(client.calls) == 15
    if damage == "wrong":
        message = {
            "selected/decisions.jsonl": "Decisions differ from the published self-annotation run",
            "aggregated/uncertainty_audit.jsonl": "Uncertainty audit differs from the published self-annotation run",
        }.get(name, message)
    with pytest.raises(ValueError, match=message):
        validate(tmp_path / "config.json", "trial")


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
    manifest["results_sha256"]["aggregated/consensus.jsonl"] = io_utils.sha256_file(path)
    io_utils.atomic_write_json(root / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Selected decisions differ from published consensus"):
        validate(cfg, "trial")


@pytest.mark.parametrize("tail_kind", ["torn_json", "torn_utf8", "no_newline"])
def test_torn_tail_raw_log_recovers_and_committed_corruption_fails(job, monkeypatch, tail_kind):
    run, root, client = job
    raw = root / "raw/sample_attempts.jsonl"
    append = records.append_jsonl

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
        patch_ctx.setattr(records, "append_jsonl", crash)
        with pytest.raises(OSError, match="power loss"):
            run()
    before = raw.read_bytes()
    assert run("--resume", "--validate-only")["status"] == "validated"
    assert raw.read_bytes() == before
    assert run("--resume")["formal"] == 3
    assert raw.read_bytes().endswith(b"\n")
    assert len(io_utils.read_jsonl(raw)) == 15
    assert len(client.calls) == (15 if tail_kind == "no_newline" else 16)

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


def test_slot_retries_preserve_success_and_parse_failure(job):
    run, root, client = job
    client.fail = {2, 4, 7}
    chat = client.chat

    def answer(*args, **kwargs):
        response = chat(*args, **kwargs)
        if len(client.calls) == 3:
            response["content"] = "invalid"
        return response

    client.chat = answer
    run("--limit", "1")
    raw = root / "raw/responses.jsonl"
    original = io_utils.read_jsonl(raw)[0]["samples"]
    run("--resume")
    run("--resume")
    run("--resume")
    attempts = io_utils.read_jsonl(root / "raw/sample_attempts.jsonl")
    assert [a["sample_index"] for a in attempts] == [0, 1, 2, 3, 4, 1, 3, 3]
    assert len(client.calls) == 8
    latest = io_utils.read_jsonl(raw)[0]["samples"]
    assert all(latest[i] == original[i] for i in (0, 2, 4))
    assert io_utils.read_jsonl(root / "selected/decisions.jsonl")[0]["existence_consensus"]["valid_votes"] == 4
    summary = io_utils.load_json(root / "manifest.json")["summary"]
    assert (summary["total_calls"], summary["committed_calls"], summary["retry_calls"]) == (5, 8, 3)


@pytest.mark.parametrize("damage", ["duplicate", "skip", "regress", "replace_success"])
def test_illegal_attempt_never_repaired(job, damage):
    from common.run_contract import bind_checkpoint
    run, root, client = job
    client.fail = {2}
    run("--limit", "1")
    log = root / "raw/sample_attempts.jsonl"
    rows = io_utils.read_jsonl(log)
    item = rows[1].copy()
    if damage == "duplicate":
        rows.append(item)
    elif damage == "regress":
        rows.pop()
    else:
        if damage == "skip":
            item["attempt_no"] += 2
        else:
            item["sample_index"] = item["sample"]["sample_index"] = 0
        item.pop("checkpoint_sha256")
        rows[1] = bind_checkpoint(item, io_utils.load_json(root / "manifest.json")["config_sha256"],
                                  "self_annotation")
    io_utils.atomic_write_jsonl(log, rows)
    original = log.read_bytes()
    with pytest.raises(ValueError):
        run("--validate-only")
    with pytest.raises(ValueError):
        run("--resume")
    assert log.read_bytes() == original and len(client.calls) == 5


@pytest.mark.parametrize("target", [*ARTIFACTS[1:], "selected/summary.json", None])
def test_t19_t25_derived_repairs_only_missing_projections_without_parent(job, tmp_path, monkeypatch, target):
    from self_annotator import reaggregate
    from self_annotator.reaggregate import reaggregate_run, repair_derived
    run, root, client = job
    config_path = tmp_path / "config.json"
    run()
    manifest = reaggregate_run(source_root=root, run_id="derived", config=load_config(config_path))
    parent = root.parent
    derived = parent / "derived"
    original = (derived/"manifest.json").read_bytes()
    root.rename(parent/"archived")
    missing = (target,) if target else (*ARTIFACTS[1:], "selected/summary.json")
    for name in missing:
        (derived/name).unlink()
    unchanged = {p: p.stat().st_mtime_ns for p in derived.rglob("*") if p.is_file()}
    with pytest.raises((ValueError, FileNotFoundError)):
        validate(config_path, "derived")
    checks = spy(monkeypatch, reaggregate, "check_artifact")
    independent = spy(monkeypatch, validator, "aggregate_records")
    assert repair_derived(config_path=config_path, run_id="derived")["formal"] == 3
    assert [c.args[0] for c in checks.call_args_list].count(derived / "parsed/samples.jsonl") == 1
    independent.assert_called_once()
    assert (derived/"manifest.json").read_bytes() == original
    assert all(p.stat().st_mtime_ns == stamp for p, stamp in unchanged.items())
    for name in ARTIFACTS:
        assert io_utils.sha256_file(derived/name) == manifest["results_sha256"][name]
    with pytest.raises((ValueError, FileNotFoundError)):
        run("--resume", run_id="derived")
    (derived/"parsed/samples.jsonl").unlink()
    with pytest.raises(ValueError, match="samples.jsonl"):
        repair_derived(config_path=config_path, run_id="derived")
    assert len(client.calls) == 15


@pytest.mark.parametrize("corrupt", ["parsed/samples.jsonl", "selected/decisions.jsonl"])
def test_s17_derived_repair_refuses_damage_before_writing_missing_files(job, tmp_path, corrupt):
    from self_annotator.reaggregate import reaggregate_run, repair_derived

    run, root, client = job
    run()
    config_path = tmp_path / "config.json"
    reaggregate_run(source_root=root, run_id="derived", config=load_config(config_path))
    derived = root.parent / "derived"
    (derived / "aggregated/consensus.jsonl").rename(tmp_path / "missing.jsonl")
    (derived / corrupt).write_text("{}\n", encoding="utf-8")
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in derived.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match=Path(corrupt).name):
        repair_derived(config_path=config_path, run_id="derived")
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in derived.rglob("*") if p.is_file()}
    assert len(client.calls) == 15


def test_t18_partial_selection_is_never_published_or_resampled(job, monkeypatch, tmp_path):
    run, root, client = job
    with monkeypatch.context() as patch:
        patch.setattr(selection, "atomic_write_jsonl", Mock(side_effect=OSError("selection interrupted")))
        with pytest.raises(OSError, match="selection interrupted"):
            run()
    assert (root/"selected/annotations.json").exists()
    assert io_utils.load_json(root/"manifest.json")["publication_status"] == "postprocessing"
    raw = root / "raw/responses.jsonl"
    original = raw.read_bytes()
    raw.write_bytes(original.replace(b"trial", b"other", 1))
    with pytest.raises(ValueError, match="responses.jsonl"):
        run("--resume", "--validate-only")
    raw.write_bytes(original)
    assert run("--validate-only") == {"status": "validated", "records": 3}
    assert not (root/"selected/decisions.jsonl").exists()
    with pytest.raises(ValueError):
        annotation_source(root / "selected/decisions.jsonl")
    monkeypatch.setattr(ask_qwen, "require_credentials", lambda *_: pytest.fail("online"))
    assert run("--resume") == validate(tmp_path/"config.json", "trial")
    assert len(client.calls) == 15


@pytest.mark.parametrize("layer", ["profile", "defaults"])
@pytest.mark.parametrize("text,error", [('[]', TypeError), ('{"model": {}, "model": {}}', ValueError)])
def test_s14_reject_invalid_profile_or_defaults_before_run(job, tmp_path, layer, text, error):
    run, root, client = job
    path = tmp_path / "config.json"
    if layer == "defaults":
        io_utils.atomic_write_json(path, {"defaults": "defaults.json"})
        path = tmp_path / "defaults.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(error, match="configuration"):
        run("--validate-only")
    assert not root.exists() and not client.calls


@pytest.mark.parametrize("layer", ["profile", "defaults"])
@pytest.mark.parametrize("key", ["aggregation", "aggregation_sha256", "consensus_schema",
                                 "annotation_schema", "schema_version"])
def test_t32_profiles_cannot_override_consensus(job, tmp_path, key, layer):
    run, root, client = job
    path = tmp_path/"config.json"
    model = io_utils.load_json(path)
    if key not in {"aggregation", "aggregation_sha256"}:
        from self_annotator.config import validate_structure

        with pytest.raises(ValueError, match=f"Unexpected config fields.*{key}"):
            validate_structure({**load_config(path), key: "legacy"})
    if layer == "defaults":
        io_utils.atomic_write_json(tmp_path/"defaults.json", {key: {}})
        model["defaults"] = "defaults.json"
    else:
        model[key] = {}
    io_utils.atomic_write_json(path, model)
    message = "consensus.json" if key in ("aggregation", "aggregation_sha256") else "Unexpected config fields"
    with pytest.raises(ValueError, match=message):
        run("--validate-only")
    assert not root.exists() and not client.calls
