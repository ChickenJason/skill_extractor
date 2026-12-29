"""Offline checks for the opt-in Helpfulness annotation history."""

from copy import deepcopy
import json

import pytest

from common import checkpoint_log, revision_prompts
from common.io_utils import atomic_write_json, atomic_write_jsonl, load_json, read_jsonl
from common.run_contract import bind_checkpoint, require_run_header, revision_config
from fusion_agent import sources as fusion
from helpfulness_interaction import reflection, reflection_runner, runner
from tests.test_helpfulness_reflection import (
    ReflectionClient, add_conversations, args, group, resume_args, sampling_setup, save_source, setup,
)
from tests.test_trf_interaction import source_fixture


FOCUS = ("--reflection-workspace", "revision_focus")
PLAIN = '{"annotated_sentence":"Use SQL ."}'
TAGGED = '{"annotated_sentence":"Use <skill>SQL</skill> ."}'


def options(source, rounds=3, *extra):
    return args(source, *FOCUS, "--reflection-rounds", str(rounds), *extra)


def files(root):
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def unexpected(*args, **kwargs):
    pytest.fail("Unexpected client, credentials or template access")


def request_bytes(messages):
    return sum(len(m["content"].encode("utf-8")) for m in messages)


@pytest.mark.parametrize("empty", [False, True])
def test_review_only_changes_annotations_and_preserves_every_rating(setup, empty):
    _, source = setup
    if empty:
        save_source(source, demos=[])
        add_conversations(source)
    actions = {2: PLAIN, 4: TAGGED, 6: TAGGED, 8: TAGGED, 10: TAGGED}
    latest, focused = ReflectionClient(actions), ReflectionClient(actions)
    runner.run(args(source, "--reflection-rounds", "5", "--run-id", "control"),
               client_factory=lambda **_: latest)
    output = group(runner.run(options(source, 5), client_factory=lambda **_: focused))
    snapshot = load_json(output.parent / "input_snapshot.json")
    record, pack = snapshot["records"][0], snapshot["revision_prompt_pack"]
    checkpoint = read_jsonl(output / "checkpoints.jsonl")[0]
    assert checkpoint["status"] == "complete"
    assert len(focused.messages) == len(latest.messages) == 10
    assert focused.parameters == latest.parameters
    assert "reflection_memory" not in str(checkpoint)
    assert set(checkpoint) == {"idx", "responses", "stage3_prompts", "status",
                               "error", "prediction", "checkpoint_sha256"}
    # The same rating changes continue after the last annotation edit ages out.
    expected = [[], [{"round": 1, "before": ["SQL"], "after": []}],
                [{"round": 2, "before": [], "after": ["SQL"], "returned_to_round": 0}],
                [{"round": 2, "before": [], "after": ["SQL"]}], []]
    for k, changes in enumerate(expected):
        audit_args = (k + 1, pack, revision_config()["budget"])
        replies = checkpoint["responses"][:2 * k + 1]
        audit = reflection.explain_revision_round(
            record, replies + ["invalid future answer"] * 3, *audit_args,
            stage3_prompts=checkpoint["stage3_prompts"])
        pending = reflection.explain_revision_round(record, replies[:-1], *audit_args)
        assert "stage3_messages" not in pending
        assert pending["stage2_messages"] == audit["stage2_messages"]
        assert audit["selected"] == audit["candidates"] == changes
        assert audit["stage3_task"] == checkpoint["stage3_prompts"][k]
        for j, stage in enumerate(("stage2", "stage3")):
            actual = focused.messages[2 * k + j]
            original = latest.messages[2 * k + j]
            want = deepcopy(original)
            if changes:
                line = json.dumps({"changes": changes}, separators=(",", ":"))
                want[1]["content"] += "\nreflection_memory: " + line
                task = want[2]["content"].splitlines(keepends=True)
                task.insert(-1 - j, pack["common"] + "\n")
                want[2]["content"] = "".join(task)
            assert actual == want == audit[stage + "_messages"]
            assert "trfs" not in str(actual).lower()
            assert request_bytes(actual) - request_bytes(original) == audit["added_bytes"][stage] <= 640
            ratings = json.loads(actual[1]["content"].splitlines()[0].removeprefix("stage2: "))["helpfulness"]
            assert [r["example_id"] for r in ratings] == ([] if empty else [1, 2])
            if k + j:
                assert all(r["reason"].startswith(f"Round {k + j}:") for r in ratings)


@pytest.mark.parametrize("rounds", [0, 1, 3])
def test_preview_resume_and_fusion_accept_only_matching_workspace(setup, rounds, monkeypatch):
    project, source = setup
    opts = options(source, rounds)
    with monkeypatch.context() as mp:
        mp.setattr(reflection_runner, "require_credentials", unexpected)
        preview = runner.run(opts, preview=True)
    assert preview["revision_memory"] == revision_config()
    request = preview["first_reflection_request"]
    client = ReflectionClient({2: PLAIN, 4: TAGGED})
    root = group(runner.run(opts, client_factory=lambda **_: client)).parent
    assert len(client.messages) == 2 * rounds
    if rounds:
        assert request["messages"] == client.messages[0]
    else:
        assert request is None and preview["reflection_note"]
    manifest = load_json(root / "manifest.json")
    snapshot = load_json(root / "input_snapshot.json")
    assert snapshot["revision_prompt_pack"] == revision_prompts.freeze_revision_pack()
    assert "revision_prompt_pack" not in snapshot["records"][0]
    assert "reflection_version" not in manifest and manifest["settings"]["reflection_workspace"] == "revision_focus"
    assert manifest["settings"]["revision_memory"] == revision_config()
    assert manifest["groups"] == [reflection.GROUP]
    for damage in ({"groups": []}, {"reflection_version": 3}, {"sources": {"trf": {}}},
                   {"sources": {"helpfulness": {}}},
                   {"settings": {**manifest["settings"], "scope": "disagree"}}):
        with pytest.raises(ValueError, match="Incompatible"):
            require_run_header({**manifest, **damage}, "self_reflection", "helpfulness")
    pair = project / "pair.json"
    atomic_write_json(pair, {"trf": str(source_fixture(project / "parents")["trf"]),
                             "helpfulness": str(root)})
    frozen, sources, *_ = fusion.freeze_sources(project, pair, limit=1)
    assert set(sources["helpfulness"]) == {"mode", "path", "run_id"}
    assert frozen["records"][0]["idx"] == 1
    monkeypatch.setattr(reflection_runner, "require_credentials", unexpected)
    assert not runner.run(resume_args())["has_errors"]
    before = files(root)
    with pytest.raises(ValueError, match="conflicts"):
        runner.run(resume_args("--reflection-workspace", "latest"))
    assert files(root) == before


def test_latest_omitted_and_explicit_are_identical_runs(setup):
    _, source = setup
    runs = []
    for extra in (("--run-id", "default"), ("--reflection-workspace", "latest")):
        opts = args(source, "--reflection-rounds", "2", *extra)
        assert "first_reflection_request" not in runner.run(opts, preview=True)
        client = ReflectionClient({2: PLAIN})
        root = group(runner.run(opts, client_factory=lambda **_: client)).parent
        manifest, snapshot = load_json(root / "manifest.json"), load_json(root / "input_snapshot.json")
        assert "reflection_version" not in manifest and manifest["groups"] == [reflection.GROUP]
        assert "revision_prompt_pack" not in snapshot
        assert manifest["settings"]["reflection_workspace"] == "latest" and "revision_memory" not in manifest["settings"]
        assert "reflection_memory" not in str(client.messages)
        runs.append((manifest["settings"], snapshot, client.messages))
    assert runs[0] == runs[1]
    assert not runner.run(resume_args("--reflection-workspace", "latest"))["has_errors"]
    with pytest.raises(ValueError, match="conflicts"):
        runner.run(resume_args(*FOCUS))


@pytest.mark.parametrize("stop", range(1, 7))
def test_resume_after_each_durable_stage_matches_uninterrupted_run(setup, monkeypatch, stop):
    _, source = setup
    actions = {2: PLAIN, 4: TAGGED, 6: PLAIN}
    control, client = ReflectionClient(actions), ReflectionClient(actions)
    expected = group(runner.run(options(source, 3, "--run-id", "control"), client_factory=lambda **_: control))
    append = checkpoint_log.append_jsonl

    def interrupt(path, event):
        append(path, event)
        if len(client.messages) == stop:
            raise OSError("simulated crash")

    with monkeypatch.context() as mp:
        mp.setattr(checkpoint_log, "append_jsonl", interrupt)
        with pytest.raises(OSError, match="simulated crash"):
            runner.run(options(source), client_factory=lambda **_: client)
    monkeypatch.setattr(revision_prompts, "render_template", unexpected)
    monkeypatch.setattr(reflection_runner, "freeze_prompts", unexpected)
    actual = group(runner.run(resume_args(), client_factory=lambda **_: client))
    assert client.messages == control.messages
    assert read_jsonl(actual / "predictions.jsonl") == read_jsonl(expected / "predictions.jsonl")
    a, b = (load_json(p.parent / "manifest.json") for p in (actual, expected))
    for key in ("usage_requests", "usage_all_attempts"):
        assert a[key] == b[key]


@pytest.mark.parametrize("damage", ["committed_task", "pack", "score", "count", "reason", "empty"])
def test_invalid_frozen_inputs_fail_before_any_log_repair(setup, monkeypatch, damage):
    project, source = setup
    if damage == "empty":
        save_source(source, demos=[])
        add_conversations(source)
    root = project / "output/helpfulness_interaction/reflection"
    client = ReflectionClient({2: PLAIN, 4: TAGGED})
    append = checkpoint_log.append_jsonl

    def interrupt(path, event):
        append(path, event)
        if len(client.messages) == 5:
            raise OSError("interrupt")

    with monkeypatch.context() as mp:
        mp.setattr(checkpoint_log, "append_jsonl", interrupt)
        with pytest.raises(OSError, match="interrupt"):
            runner.run(options(source), client_factory=lambda **_: client)
    if damage == "committed_task":
        path = root / checkpoint_log.UPDATES
        events = read_jsonl(path)
        last = events[-1]
        last.pop("checkpoint_sha256")
        last["stage3_prompt"] += "altered"
        events[-1] = bind_checkpoint(last, load_json(root / "manifest.json")["config_sha256"], reflection.GROUP)
        atomic_write_jsonl(path, events)
        error = "self_reflection_all idx=1 round=3 stage3: Saved Stage 3"
    else:
        path = root / "input_snapshot.json"
        snapshot = load_json(path)
        if damage == "pack":
            del snapshot["revision_prompt_pack"]
            error = "revision prompt pack"
        else:
            task = snapshot["records"][0]["reflection_prompts"][-1]
            old, new = {"score": ("1 to 5", "0 to 5"), "count": ("through 2", "through 1"),
                        "reason": ("16 words", "17 words"), "empty": ("helpfulness", "trfs")}[damage]
            task["stage2"] = task["stage2"].replace(old, new)
            error = "rating constraints|task layout"
        atomic_write_json(path, snapshot)
    before = files(root)
    monkeypatch.setattr(reflection_runner, "require_credentials", unexpected)
    with pytest.raises(ValueError, match=error):
        runner.run(resume_args())
    assert files(root) == before


@pytest.mark.parametrize("invalid", ["missing", "duplicate", "score", "reason"])
def test_invalid_rating_in_review_retries_same_stage_without_fallback(setup, invalid):
    _, source = setup
    ratings = [{"example_id": i, "score": 4, "reason": "Relevant."} for i in (1, 2)]
    if invalid == "missing":
        ratings.pop()
    else:
        key, value = {"duplicate": ("example_id", 1), "score": ("score", 6), "reason": ("reason", "word " * 17)}[invalid]
        ratings[-1][key] = value
    client = ReflectionClient({2: PLAIN, 3: json.dumps({"helpfulness": ratings})})
    out = group(runner.run(options(source, 2), client_factory=lambda **_: client))
    saved = read_jsonl(out / "checkpoints.jsonl")[0]
    assert saved["status"] == "format_error" and saved["prediction"] is None
    assert len(saved["responses"]) == 2 and len(saved["stage3_prompts"]) == 1
    assert "reflection_memory:" in client.messages[-1][1]["content"]
    retry = ReflectionClient({2: TAGGED})
    assert not runner.run(resume_args(*FOCUS), client_factory=lambda **_: retry)["has_errors"]
    assert retry.messages[0] == client.messages[-1] and len(retry.messages) == 2


@pytest.mark.parametrize("workspace", ["latest", "revision_focus"])
def test_workspace_rejected_for_sampling_and_reaggregation_even_on_resume(setup, workspace):
    project, source = setup
    flags = ["--reflection-workspace", workspace]
    for extra in (["--helpfulness-run", str(source)], ["--variant", "multi_sample", "--resume"],
                  ["--reaggregate-from", "samples"]):
        with pytest.raises(SystemExit):
            runner.parse_args(["--run-id", "reflection", *flags, *extra])
    path = project / "output/helpfulness_interaction/reflection/manifest.json"
    atomic_write_json(path, {"mode": "multi_sample"})
    with pytest.raises(ValueError, match="reflection-workspace"):
        runner.run(resume_args(*flags), client_factory=unexpected)
