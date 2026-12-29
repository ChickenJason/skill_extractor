"""Guidance must reach real Stage 3 requests and remain frozen across resume."""

import json
from pathlib import Path

import pytest

from tests.test_trf_interaction import fixture, load_json, mutate_json, Client, args as mixed_args
from tests.test_trf_sampling import sampling_fixture, args, resume_args, SamplingClient
from tests.test_trf_reflection import reflection_args, ReflectionClient
from tests.test_trf_consensus_voting import file_hashes
from common.io_utils import read_jsonl
from common.skill_spans import parse_response_with_reconstruction
from common.skill_prompts import (
    TRF_EXAMPLE_GUIDANCE, TRF_REVIEW_GUIDANCE, TRF_ROLES, TRF_STAGE2_SELECTION,
    TRF_STAGE3_BOUNDARY_GUIDANCE,
)
from common.qwen_client import QwenRequestError
from bidirectional_interaction.prompts import build_task
from fusion_agent.prompts import render_messages
from trf_inference import core as inference
from trf_interaction import core, runner, reflection, sources


@pytest.mark.parametrize("sentence,annotated,text,start,end", [
    ("Use Python \x96 Python", "Use <skill>Python</skill> - Python", "Python", 4, 10),
    ("Use Python \x96 Python", "Use Python - <skill>Python</skill>", "Python", 13, 19),
    ("SQL \x95 SQL", "<skill>SQL</skill> • SQL", "SQL", 0, 3),
])
def test_mojibake_repair_keeps_the_tagged_occurrence(sentence, annotated, text, start, end):
    prediction, reconstruction = parse_response_with_reconstruction(
        json.dumps({"annotated_sentence": annotated}), sentence,
    )
    assert reconstruction["status"] == "projected"
    assert prediction["spans"] == [{"text": text, "start": start, "end": end}]


def test_normal_inference_guidance_and_literal_output_contract():
    sentence = "Experience in project planning is required."
    prompts = inference.build_prompts({"idx": 0, "sentence": sentence, "query_decision": {"status": "negative", "spans": []}}, {"demonstrations": []})
    assert "TRF" not in prompts["stage1"]
    assert "a Skill itself, part of a longer Skill expression" in prompts["stage2"]
    assert "a Skill is more likely to occur nearby" in prompts["stage2"]
    assert "absent from the example text" in prompts["stage2"]
    assert "Copy each selected word exactly as written in the target" in prompts["stage2"]
    assert '{"trfs":[]}' in prompts["stage2"]
    assert "the word itself and nearby phrases" in prompts["stage3"]
    assert "Do not tag a word solely because it is a TRF" in prompts["stage3"]
    assert "even if no TRF was identified" in prompts["stage3"]
    assert 'Mark only "project management"' in prompts["stage3"]
    assert prompts["stage3"].count(TRF_STAGE3_BOUNDARY_GUIDANCE.strip()) == 1
    assert "object, domain, tool, or method" in prompts["stage3"]
    assert "not verified skill boundaries" in prompts["stage3"]
    assert prompts["stage3"].count("Target sentence:") == 1
    assert prompts["stage3"].endswith(f'Target sentence: "{sentence}"')
    assert "one field, annotated_sentence" in prompts["stage3"]
    assert "empty, nested, overlapping" in prompts["stage3"]
    assert "character for character" in prompts["stage3"]
    for stage in ("stage1", "stage2"):
        assert TRF_STAGE3_BOUNDARY_GUIDANCE.strip() not in prompts[stage]


def test_trf_review_guidance_is_scoped_to_the_expert(fixture):
    _, roots = fixture
    record = sources.freeze_sources(roots["trf"], roots["helpfulness"])["records"][0]
    for variant in ("evidence", "evidence_answer"):
        task = core.build_stage4_prompt(record, variant)
        assert TRF_ROLES in task and TRF_REVIEW_GUIDANCE in task
    for branch in ("trf", "helpfulness"):
        task = build_task(branch, record["sentence"])
        assert TRF_ROLES not in task and TRF_REVIEW_GUIDANCE not in task
    system, workspace, task = render_messages({
        "sentence": record["sentence"], "predictions": {"trf": [], "helpfulness": []},
    })
    assert TRF_ROLES in system["content"]
    assert TRF_ROLES not in workspace["content"] and TRF_ROLES not in task["content"]


@pytest.mark.parametrize("already_present", [False, True])
def test_sampling_copies_source_without_rewriting(sampling_fixture, already_present):
    _, roots = sampling_fixture
    source = roots["trf"]
    path = source / "prompts/records.json"
    if not already_present:
        mutate_json(path, lambda rows: rows[0]["prompts"].update(stage3="Unverified text"))
    saved = load_json(path)[0]["prompts"]
    source_before = file_hashes(source)
    client = SamplingClient({2: QwenRequestError("failure", attempts=1, retriable=True)})
    result = runner.run(args(roots, "--samples", "1"), client_factory=lambda **_: client)
    snapshot = Path(result["run_root"]) / "input_snapshot.json"
    actual = load_json(snapshot)["records"][0]["prompts"]
    assert actual["stage1"] == saved["stage1"] and actual["stage2"] == saved["stage2"]
    assert TRF_STAGE2_SELECTION in client.messages[0][-1]["content"]
    assert actual["stage3"].count(TRF_STAGE3_BOUNDARY_GUIDANCE.strip()) == int(already_present)
    assert actual["stage3"] == saved["stage3"]
    assert client.messages[-1][-1]["content"] == actual["stage3"]
    assert file_hashes(source) == source_before
    if not already_present:
        mutate_json(snapshot, lambda data: data["records"][0]["prompts"].update(stage3="Saved retry task"))
    frozen = snapshot.read_bytes()
    path.unlink()
    retry = SamplingClient()
    runner.run(resume_args(), client_factory=lambda **_: retry)
    assert retry.messages[-1][-1]["content"] == (actual["stage3"] if already_present else "Saved retry task")
    assert snapshot.read_bytes() == frozen


@pytest.mark.parametrize("variant", ["self_reflection", "all"])
def test_every_reflection_round_uses_guidance_and_keeps_original_history(fixture, monkeypatch, variant):
    _, roots = fixture
    source_before = file_hashes(roots["trf"])
    options = reflection_args(roots, "--reflection-rounds", "2")
    if variant == "all":
        options.variant, options.scope, options.helpfulness_run = "all", "all", str(roots["helpfulness"])
    # The first reflection Stage 3 fails; resume must use exactly its frozen prompt.
    offset = 2 if variant == "all" else 0
    actions = {2 + offset: QwenRequestError("failure", attempts=1, retriable=True)}
    if offset:
        actions.update({i: '{"annotated_sentence":"Use <skill>SQL</skill> ."}' for i in (1, 2)})
    client = ReflectionClient(actions)
    result = runner.run(options, client_factory=lambda **_: client)
    root = Path(result["run_root"])
    frozen = load_json(root / "input_snapshot.json")["records"][0]
    prefix = frozen["reflection_prefix"]
    assert TRF_EXAMPLE_GUIDANCE in prefix
    for prompts in frozen["reflection_prompts"]:
        assert TRF_STAGE2_SELECTION in prompts["stage2"]
        assert prompts["stage3"].count(TRF_STAGE3_BOUNDARY_GUIDANCE.strip()) == 1
        assert "Target sentence:" not in prompts["stage3"]
        assert prompts["stage3"].count("Return only") == 1
        assert "Review the preceding conversation" not in prompts["stage3"]
        assert set(prompts) == {"stage2", "stage3"}
        assert TRF_STAGE3_BOUNDARY_GUIDANCE.strip() not in prompts["stage2"]
    for messages in client.messages[offset:]:
        assert len(messages) == 3
        assert [item["role"] for item in messages] == ["system", "user", "user"]
        assert messages[0]["content"] == prefix
        assert "Target sentence:" in prefix
        assert messages[-1]["content"] in (
            frozen["reflection_prompts"][0]["stage2"],
            frozen["reflection_prompts"][0]["stage3"],
            frozen["reflection_prompts"][1]["stage2"],
            frozen["reflection_prompts"][1]["stage3"],
        )
    assert file_hashes(roots["trf"]) == source_before
    # The committed Stage 3 task takes precedence over the original snapshot.
    mutate_json(root / "input_snapshot.json", lambda data:
                data["records"][0]["reflection_prompts"][0].update(stage3="Changed snapshot task"))
    retry = ReflectionClient()
    runner.run(runner.parse_args(["--run-id", "experiment", "--resume"]), client_factory=lambda **_: retry)
    assert retry.messages[0] == client.messages[-1]
    for position in (0, 2):
        assert retry.messages[position][-1]["content"] == frozen["reflection_prompts"][position // 2]["stage3"]
    manifest = load_json(root / "manifest.json")
    assert not {"template_sha256", "prompts_sha256"} & manifest.keys()


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("renderer", ["build_reflection_prefix", "build_reflection_prompts"])
def test_reflection_reuses_saved_prompts_after_template_changes(fixture, monkeypatch, mixed, renderer):
    _, roots = fixture
    options = mixed_args(roots, "--limit", "1") if mixed else reflection_args(roots)
    result = runner.run(options, client_factory=lambda **_: Client() if mixed else ReflectionClient())
    root = Path(result["run_root"])
    snapshot = root / "input_snapshot.json"
    before = snapshot.read_bytes()
    monkeypatch.setattr(reflection, renderer, lambda *_: pytest.fail("Unexpected re-render"))
    monkeypatch.setattr(runner, "require_credentials", lambda *a, **kw: pytest.fail("No calls"))
    runner.run(runner.parse_args(["--run-id", "experiment", "--resume"]))
    assert snapshot.read_bytes() == before


def test_evidence_resume_does_not_check_live_templates(fixture, monkeypatch):
    _, roots = fixture
    options = mixed_args(roots, "--variant", "evidence", "--scope", "all", "--limit", "1")
    client = Client({1: QwenRequestError("failure", attempts=1, retriable=True)})
    result = runner.run(options, client_factory=lambda **_: client)
    root = Path(result["run_root"])
    manifest = load_json(root / "manifest.json")
    assert not {"template_sha256", "prompts_sha256"} & manifest.keys()
    assert "evidence_all/prompts.jsonl" not in manifest["results_sha256"]
    path = root / "evidence_all/prompts/records.json"
    mutate_json(path, lambda rows: rows[0]["messages"][-1].update(content="Saved evidence task"))
    before = path.read_bytes()
    monkeypatch.setattr(core, "build_stage4_prompt", lambda *_: pytest.fail("Unexpected re-render"))
    retry = Client()
    resume = runner.parse_args(["--run-id", "experiment", "--resume"])
    assert not runner.run(resume, client_factory=lambda **_: retry)["has_errors"]
    assert len(retry.messages) == 1
    assert retry.messages[0][:-1] == client.messages[0][:-1]
    assert retry.messages[0][-1]["content"] == "Saved evidence task"
    exported = read_jsonl(root / "evidence_all/prompts.jsonl")
    assert exported[0]["prompts"]["stage4"] == retry.messages[0][-1]["content"]
    assert path.read_bytes() == before
