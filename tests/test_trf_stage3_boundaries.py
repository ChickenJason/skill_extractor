"""Guidance must reach real Stage 3 requests and remain frozen across resume."""

from pathlib import Path

import pytest

from tests.test_trf_interaction import fixture, load_json, mutate_json
from tests.test_trf_sampling import sampling_fixture, args, resume_args, SamplingClient
from tests.test_trf_reflection import reflection_args, ReflectionClient
from tests.test_trf_consensus_voting import file_hashes
from common.skill_prompts import TRF_STAGE3_BOUNDARY_GUIDANCE
from common.qwen_client import QwenRequestError
from trf_inference import core as inference
from trf_interaction import core, runner, sampling_runner, reflection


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
def test_sampling_adds_guidance_once_freezes_and_never_changes_source(sampling_fixture, monkeypatch, already_present):
    _, roots = sampling_fixture
    source = roots["trf"]
    path = source / "prompts/records.json"
    if not already_present:
        def legacy(rows):
            for row in rows:
                row["prompts"]["stage3"] = row["prompts"]["stage3"].replace(TRF_STAGE3_BOUNDARY_GUIDANCE, "")
                row["prompt_version"] = "skill-trf-three-stage-v3-shared-stage1"
        mutate_json(path, legacy)
    saved = load_json(path)[0]["prompts"]
    source_before = file_hashes(source)
    client = SamplingClient({3: QwenRequestError("failure", attempts=1, retriable=True)})
    result = runner.run(args(roots, "--samples", "1"), client_factory=lambda **_: client)
    snapshot = Path(result["run_root"]) / "input_snapshot.json"
    actual = load_json(snapshot)["records"][0]["prompts"]
    assert actual["stage1"] == saved["stage1"] and actual["stage2"] == saved["stage2"]
    assert actual["stage3"].count(TRF_STAGE3_BOUNDARY_GUIDANCE.strip()) == 1
    assert actual["stage3"] == (saved["stage3"] if already_present else TRF_STAGE3_BOUNDARY_GUIDANCE + saved["stage3"])
    assert client.messages[-1][-1]["content"] == actual["stage3"]
    assert file_hashes(source) == source_before
    frozen = snapshot.read_bytes()
    monkeypatch.setattr(sampling_runner, "ensure_trf_stage3_boundary_guidance", lambda *a: pytest.fail("No prompt rebuilding on resume"))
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
    for prompts in frozen["reflection_prompts"]:
        assert prompts["stage3"].count(TRF_STAGE3_BOUNDARY_GUIDANCE.strip()) == 1
        assert prompts["stage3"].count("Target sentence:") == 1
        assert prompts["stage3"].count("Return only") == 1
        assert all(TRF_STAGE3_BOUNDARY_GUIDANCE.strip() not in prompts[s] for s in ("stage1", "stage2"))
    for messages in client.messages[offset:]:
        assert messages[:6] == frozen["trf_history"]
    assert file_hashes(roots["trf"]) == source_before
    monkeypatch.setattr(reflection, "build_reflection_prompts", lambda *a: pytest.fail("Frozen prompts only"))
    retry = ReflectionClient()
    runner.run(runner.parse_args(["--run-id", "experiment", "--resume"]), client_factory=lambda **_: retry)
    assert retry.messages[0] == client.messages[-1]
    for position in (0, 3):
        assert retry.messages[position][-1]["content"] == frozen["reflection_prompts"][position // 3]["stage3"]
    assert load_json(root / "manifest.json")["prompt_version"] == core.PROMPT_VERSION


@pytest.mark.parametrize("version", [None, "skill-trf-interaction-v5-concise-reflection"])
def test_standalone_reflection_rejects_old_prompt_version_without_writes(fixture, monkeypatch, version):
    _, roots = fixture
    result = runner.run(reflection_args(roots), client_factory=lambda **_: ReflectionClient())
    root = Path(result["run_root"])
    def change(manifest):
        if version is None:
            manifest.pop("prompt_version")
        else:
            manifest["prompt_version"] = version
    mutate_json(root / "manifest.json", change)
    before = file_hashes(root)
    monkeypatch.setattr(runner, "require_credentials", lambda *_args, **_kwargs: pytest.fail("No calls"))
    with pytest.raises(ValueError, match="reflection prompt version"):
        runner.run(runner.parse_args(["--run-id", "experiment", "--resume"]))
    assert file_hashes(root) == before
