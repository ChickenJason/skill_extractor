"""Guidance must reach real Stage 3 requests and remain frozen across resume."""

from pathlib import Path

import pytest

from tests.test_trf_interaction import fixture, load_json, mutate_json, Client, args as mixed_args
from tests.test_trf_sampling import sampling_fixture, args, resume_args, SamplingClient
from tests.test_trf_reflection import reflection_args, ReflectionClient
from tests.test_trf_consensus_voting import file_hashes
from common.skill_prompts import TRF_STAGE3_BOUNDARY_GUIDANCE
from common.qwen_client import QwenRequestError
from trf_inference import core as inference
from trf_interaction import core, runner, reflection


def test_normal_inference_guidance_and_literal_output_contract():
    sentence = "Experience in project planning is required."
    prompts = inference.build_prompts({"idx": 0, "sentence": sentence}, {"demonstrations": []})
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


@pytest.mark.parametrize("already_present", [False, True])
def test_sampling_checks_and_copies_source_without_rewriting(sampling_fixture, monkeypatch, already_present):
    _, roots = sampling_fixture
    source = roots["trf"]
    path = source / "prompts/records.json"
    if not already_present:
        mutate_json(path, lambda rows: rows[0]["prompts"].update(stage3="Unverified text"))
        with pytest.raises(ValueError, match="Frozen prompts changed"):
            runner.run(args(roots, "--samples", "1"), preview=True)
        return
    saved = load_json(path)[0]["prompts"]
    source_before = file_hashes(source)
    client = SamplingClient({3: QwenRequestError("failure", attempts=1, retriable=True)})
    result = runner.run(args(roots, "--samples", "1"), client_factory=lambda **_: client)
    snapshot = Path(result["run_root"]) / "input_snapshot.json"
    actual = load_json(snapshot)["records"][0]["prompts"]
    assert actual["stage1"] == saved["stage1"] and actual["stage2"] == saved["stage2"]
    assert actual["stage3"].count(TRF_STAGE3_BOUNDARY_GUIDANCE.strip()) == 1
    assert actual["stage3"] == saved["stage3"]
    assert client.messages[-1][-1]["content"] == actual["stage3"]
    assert file_hashes(source) == source_before
    frozen = snapshot.read_bytes()
    path.unlink()
    retry = SamplingClient()
    runner.run(resume_args(), client_factory=lambda **_: retry)
    assert retry.messages[-1][-1]["content"] == actual["stage3"]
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
    actions = {3 + offset: QwenRequestError("failure", attempts=1, retriable=True)}
    if offset:
        actions.update({i: '{"annotated_sentence":"Use <skill>SQL</skill> ."}' for i in (1, 2)})
    client = ReflectionClient(actions)
    result = runner.run(options, client_factory=lambda **_: client)
    root = Path(result["run_root"])
    frozen = load_json(root / "input_snapshot.json")["records"][0]
    prefix = frozen["reflection_prefix"]
    for prompts in frozen["reflection_prompts"]:
        assert prompts["stage3"].count(TRF_STAGE3_BOUNDARY_GUIDANCE.strip()) == 1
        assert "Target sentence:" not in prompts["stage3"]
        assert prompts["stage3"].count("Return only") == 1
        assert "Review the preceding conversation" not in prompts["stage3"]
        assert all(TRF_STAGE3_BOUNDARY_GUIDANCE.strip() not in prompts[s] for s in ("stage1", "stage2"))
    for messages in client.messages[offset:]:
        assert len(messages) == 3
        assert [item["role"] for item in messages] == ["system", "user", "user"]
        assert messages[0]["content"] == prefix
        assert "Target sentence:" in prefix
        assert messages[-1]["content"] in (
            frozen["reflection_prompts"][0]["stage1"],
            frozen["reflection_prompts"][0]["stage2"],
            frozen["reflection_prompts"][0]["stage3"],
            frozen["reflection_prompts"][1]["stage1"],
            frozen["reflection_prompts"][1]["stage2"],
            frozen["reflection_prompts"][1]["stage3"],
        )
    assert file_hashes(roots["trf"]) == source_before
    retry = ReflectionClient()
    runner.run(runner.parse_args(["--run-id", "experiment", "--resume"]), client_factory=lambda **_: retry)
    assert retry.messages[0] == client.messages[-1]
    for position in (0, 3):
        assert retry.messages[position][-1]["content"] == frozen["reflection_prompts"][position // 3]["stage3"]
    manifest = load_json(root / "manifest.json")
    assert len(manifest["template_sha256"]) == 64


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("renderer", ["build_reflection_prefix", "build_reflection_prompts"])
def test_reflection_rejects_template_changes_before_writes(fixture, monkeypatch, mixed, renderer):
    _, roots = fixture
    options = mixed_args(roots, "--limit", "1") if mixed else reflection_args(roots)
    result = runner.run(options, client_factory=lambda **_: Client() if mixed else ReflectionClient())
    root = Path(result["run_root"])
    before = file_hashes(root)
    original = getattr(reflection, renderer)
    def changed(*args):
        value = original(*args)
        if isinstance(value, str):
            return value + " updated"
        return {**value, "stage3": value["stage3"] + " updated"}
    monkeypatch.setattr(reflection, renderer, changed)
    monkeypatch.setattr(runner, "require_credentials", lambda *a, **kw: pytest.fail("No calls"))
    with pytest.raises(ValueError, match="new run-id"):
        runner.run(runner.parse_args(["--run-id", "experiment", "--resume"]))
    assert file_hashes(root) == before


def test_evidence_resume_checks_only_active_templates(fixture, monkeypatch):
    _, roots = fixture
    options = mixed_args(roots, "--variant", "evidence", "--scope", "all", "--limit", "1")
    result = runner.run(options, client_factory=lambda **_: Client())
    root = Path(result["run_root"])
    resume = runner.parse_args(["--run-id", "experiment", "--resume"])
    monkeypatch.setattr(reflection, "build_reflection_prefix", lambda r: "unrelated")
    runner.run(resume)
    before = file_hashes(root)
    original = core.build_stage4_prompt
    monkeypatch.setattr(core, "build_stage4_prompt", lambda *a: original(*a) + " changed")
    with pytest.raises(ValueError, match="new run-id"):
        runner.run(resume)
    assert file_hashes(root) == before
