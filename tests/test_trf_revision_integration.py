"""Offline TRF workspace protocol, per-stage recovery and read-only replay."""

import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pytest
from common import checkpoint_log, revision_prompts, revision_reflection
from common.io_utils import atomic_write_json, atomic_write_jsonl, load_json, read_jsonl
from common.run_contract import (
    bind_checkpoint,
    checked_checkpoint,
    checkpoint_identity,
    require_run_header,
    revision_config,
)
from common.skill_spans import parse_stage3_with_annotation
from fusion_agent import sources as fusion
from trf_interaction import reflection, runner, sources

from tests import test_trf_interaction
from tests.run_fixtures import publish_results, with_extra_field
from tests.test_trf_interaction import Client, raw
from tests.test_trf_interaction import args as mixed_args
from tests.test_trf_reflection import reflection_args, resume_args

fixture = test_trf_interaction.fixture
FOCUS = ("--reflection-workspace", "revision_focus")
ALL = "self_reflection_all"
PLAIN = '{"annotated_sentence":"Use SQL ."}'
TAGGED = '{"annotated_sentence":"Use <skill>SQL</skill> ."}'


def options(roots, mixed=False, rounds=3, *extra):
    args = mixed_args if mixed else reflection_args
    return args(roots, *FOCUS, "--scope", "all", "--limit", "1", "--reflection-rounds",
                str(rounds), *extra)


def files(root):
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def no_client(*args, **kwargs):
    pytest.fail("unexpected model access")


def tagged(value):
    return json.dumps({"annotated_sentence": value})


@pytest.mark.parametrize("history_size", [4, 6])
@pytest.mark.parametrize("idx,baseline,first,initial_cues,new_cues", [
    (117, "Experiences with <skill>user testing</skill> and <skill>understanding the results</skill>",
     "Experiences with <skill>user testing</skill> and understanding the results",
     ["user", "testing"], ["user", "testing"]),
    (202, "<skill>interface</skill> <skill>optics</skill> <skill>electronics</skill> and <skill>software</skill> .",
     "<skill>interface optics electronics and software</skill> .",
     ["interface", "optics", "electronics", "software"], ["interface", "optics", "electronics", "software"]),
    (12, "You must be able to <skill>read</skill> and <skill>understand addresses and house numbers</skill>",
     "You must be able to <skill>read and understand addresses and house numbers</skill>",
     ["and"], ["read", "understand"]),
])
def test_replay_four_rounds_and_explain_only_committed_inputs(
        history_size, idx, baseline, first, initial_cues, new_cues):
    sentence = baseline.replace("<skill>", "").replace("</skill>", "")
    pred = parse_stage3_with_annotation(tagged(baseline), sentence)[0]
    history = [{"role": ("user", "assistant")[pos % 2], "content": "frozen"}
               for pos in range(history_size)]
    history[-3]["content"] = json.dumps({"trfs": initial_cues})
    history[-1]["content"] = tagged(baseline)
    record = {"idx": idx, "sentence": sentence, "trf_eligible": True, "trf_history": history,
              "trf": {"prediction": pred, "demonstrations": []},
              "initial_annotation": '{"has_skill":false,"skills":[]}'}
    reflection.freeze_prompts([record], 4, [ALL])
    pack = revision_prompts.freeze_revision_pack()
    cfg = {"pack": pack, "budget": revision_config()["budget"]}
    state = reflection.RevisionReflectionState(record, ALL, 4, **cfg)
    latest = reflection.ReflectionState(record, ALL, 4)
    previous = baseline
    for number in range(1, 5):
        current = baseline if number >= 2 and idx == 202 else first
        for stage, reply in [("stage2", json.dumps({"trfs": new_cues})), ("stage3", tagged(current))]:
            prompt = state.next_prompt()
            original = latest.next_prompt()
            assert prompt["stage"] == stage and prompt["round"] == number
            assert prompt["messages"][0] == original["messages"][0]
            expect_memory = number in (2, 3) or (number == 4 and idx == 202)
            if not expect_memory:
                assert prompt == original
            assert prompt["messages"][2]["content"].count(pack["common"]) == int(expect_memory)
            workspace = dict(line.split(": ", 1) for line in prompt["messages"][1]["content"].splitlines())
            expected = initial_cues if number == 1 and stage == "stage2" else new_cues
            assert json.loads(workspace["stage2"]) == {"trfs": expected}
            assert json.loads(workspace["stage3"]) == {"annotated_sentence": previous}
            if stage == "stage2":
                memory = workspace.get("reflection_memory")
            assert workspace.get("reflection_memory") == memory
            if idx == 202 and number == 3:
                assert json.loads(memory)["changes"][0]["returned_to_round"] == 0
            if idx == 12 and memory:
                assert '"and"' not in memory
            audit = reflection.explain_revision_round(
                record, state.responses, number, **cfg, stage3_prompts=state.stage3_prompts)
            assert audit[stage + "_messages"] == prompt["messages"]
            if stage == "stage2":
                assert "stage3_messages" not in audit and audit["stage3_task"] == prompt["stage3_template"]
            else:
                # Deliberately corrupt the current annotation and every future response.
                assert audit == reflection.explain_revision_round(
                    record, state.responses + ["bad"] * 5, number, **cfg,
                    stage3_prompts=state.stage3_prompts + ["unused"])
            restored = reflection.RevisionReflectionState(record, ALL, 4, deepcopy(state.checkpoint()), **cfg)
            restored.preflight()
            assert restored.next_prompt() == prompt
            for target, request in [(latest, original), (state, prompt)]:
                result = reflection.run_reflection_step(
                    Client({1: reply}), request, {"temperature": 0., "max_tokens": 1024})
                target.accept(result)
            if number < 4 or stage == "stage2":
                assert state.prediction is None
        previous = current
    assert state.next_prompt() is None and state.prediction == latest.prediction
    assert not state.history and state._view is None


def test_resume_and_audit_decode_each_annotation_once(fixture, monkeypatch):
    _, roots = fixture
    client = Client({2: PLAIN, 3: '{"trfs":["SQL"]}', 4: TimeoutError("interrupted")})
    root = Path(runner.run(options(roots, False, 2), client_factory=lambda **_: client)["run_root"])
    snapshot = load_json(root / "input_snapshot.json")
    record = snapshot["records"][0]
    row = read_jsonl(root / ALL / "checkpoints.jsonl")[0]
    checkpoint = checked_checkpoint(row, load_json(root / "manifest.json")["config_sha256"], ALL)
    cfg = {"pack": snapshot["revision_prompt_pack"], "budget": revision_config()["budget"]}
    baseline = record["trf_history"][-1]["content"]
    decode = Mock(wraps=json.loads)
    monkeypatch.setattr(json, "loads", decode)

    state = reflection.RevisionReflectionState(record, ALL, 2, checkpoint, **cfg)
    state.preflight()
    assert state.next_prompt()["messages"] == client.messages[3]
    assert [c.args[0] for c in decode.call_args_list if c.args[0] in (baseline, PLAIN)] == [baseline, PLAIN]
    decode.reset_mock()
    audit = reflection.explain_revision_round(record, state.responses, 2, **cfg,
                                              stage3_prompts=state.stage3_prompts)
    assert audit["stage2_messages"] == client.messages[2] and audit["stage3_messages"] == client.messages[3]
    assert [c.args[0] for c in decode.call_args_list if c.args[0] in (baseline, PLAIN)] == [baseline, PLAIN]

    # The final answer still goes through the Stage 3 parser but has no next round to feed.
    snapshot_spy = Mock(wraps=revision_reflection.annotation_snapshot)
    monkeypatch.setattr(revision_reflection, "annotation_snapshot", snapshot_spy)
    state.accept(reflection.run_reflection_step(Client({1: TAGGED}), state.next_prompt(),
                                                {"temperature": 0., "max_tokens": 1024}))
    snapshot_spy.assert_not_called()
    assert state.prediction == record["trf"]["prediction"] and not state.history


@pytest.mark.parametrize("mixed", [False, True])
def test_later_record_with_different_task_text_is_still_checked(fixture, mixed):
    _, roots = fixture
    opts = options(roots, mixed, 2, "--limit", "2")
    root = Path(runner.run(opts, client_factory=lambda **_: Client())["run_root"])
    path = root / "input_snapshot.json"
    snapshot = load_json(path)
    first, second = snapshot["records"]
    assert first["reflection_prompts"] == second["reflection_prompts"]
    second["reflection_prompts"][1]["stage3"] += "misplaced output constraint\n"
    atomic_write_json(path, snapshot)
    before = files(root)
    with pytest.raises(ValueError, match="task layout: stage3"):
        runner.run(resume_args(), client_factory=no_client)
    assert files(root) == before


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("rounds", [0, 1, 3])
def test_preview_workspace_and_implicit_resume(fixture, monkeypatch, mixed, rounds):
    project, roots = fixture
    opts = options(roots, mixed, rounds)
    with monkeypatch.context() as mp:
        mp.setattr(runner, "require_credentials", no_client)
        preview = runner.run(opts, preview=True)
    request = preview["first_reflection_request"]
    assert preview["revision_memory"] == revision_config()
    assert preview["reflection_workspace"] == "revision_focus"
    assert bool(request) == bool(rounds)
    offset = 2 if mixed else 0
    client = Client({offset + 2: PLAIN, offset + 4: TAGGED})
    result = runner.run(opts, client_factory=lambda **_: client)
    root = Path(result["run_root"])
    snapshot = load_json(root / "input_snapshot.json")
    manifest = load_json(root / "manifest.json")
    assert "reflection_version" not in manifest and manifest["settings"]["reflection_workspace"] == "revision_focus"
    assert manifest["settings"]["revision_memory"] == revision_config()
    assert set(manifest["settings"]["revision_memory"]) == {"window_rounds", "max_changes", "max_returns", "budget"}
    assert set(snapshot["revision_prompt_pack"]) == {"common", "region_note", "suffix_lines"}
    assert snapshot["revision_prompt_pack"] == revision_prompts.freeze_revision_pack()
    assert "revision_prompt_pack" not in snapshot["records"][0]
    assert len(client.messages) == 2 * rounds + offset
    if rounds:
        assert request["messages"] == client.messages[offset]
    if mixed:
        assert snapshot["interaction_settings"] == manifest["settings"]
        assert all("reflection_memory" not in str(m) for m in client.messages[:offset])
    else:
        pair = project / "pair.json"
        atomic_write_json(pair, {"trf": str(root), "helpfulness": str(roots["helpfulness"])})
        inputs, sources, settings, _ = fusion.freeze_sources(project, pair, limit=1)
        assert set(sources["trf"]) == {"mode", "path", "run_id"} and settings == manifest["settings"]
        assert inputs["records"][0]["idx"] == 1
    monkeypatch.setattr(runner, "require_credentials", no_client)
    assert not runner.run(resume_args())["has_errors"]
    before = files(root)
    with pytest.raises(ValueError, match="conflicts"):
        runner.run(resume_args("--reflection-workspace", "latest"))
    assert before == files(root)


@pytest.mark.parametrize("mixed", [False, True])
def test_latest_omitted_and_explicit_use_identical_inputs(fixture, mixed, monkeypatch):
    _, roots = fixture
    # The mixed snapshot includes the wall-clock time of each independent freeze.
    monkeypatch.setattr(sources, "utc_now", lambda: "2026-01-01T00:00:00+00:00")
    runs = []
    for strategy in (None, "latest"):
        opts = options(roots, mixed, 2)
        opts.reflection_workspace = strategy
        opts.run_id = "experiment" if strategy else "default"
        preview = runner.run(opts, preview=True)
        assert "reflection_workspace" not in preview and "first_reflection_request" not in preview
        client = Client({4 if mixed else 2: PLAIN})
        root = Path(runner.run(opts, client_factory=lambda client=client, **_: client)["run_root"])
        manifest = load_json(root / "manifest.json")
        snapshot = load_json(root / "input_snapshot.json")
        settings = manifest["settings"]
        assert "reflection_version" not in manifest and "revision_prompt_pack" not in snapshot
        assert settings["reflection_workspace"] == "latest" and "revision_memory" not in settings
        assert "reflection_memory" not in str(client.messages)
        runs.append((settings, snapshot, client.messages))
    assert runs[0] == runs[1]
    assert not runner.run(resume_args("--reflection-workspace", "latest"), client_factory=no_client)["has_errors"]
    with pytest.raises(ValueError, match="conflicts"):
        runner.run(resume_args(*FOCUS), client_factory=no_client)


@pytest.mark.parametrize("mixed", [False, True])
def test_reject_incompatible_settings_and_frozen_pack_before_repair(fixture, mixed):
    _, roots = fixture
    root = Path(runner.run(options(roots, mixed, 1), client_factory=lambda **_: Client())["run_root"])
    manifest = load_json(root / "manifest.json")
    for mode, branch, variant in [("self_reflection", "helpfulness", "self_reflection"),
                                  ("trf_interaction", "trf", "evidence"),
                                  ("multi_sample", "trf", "multi_sample")]:
        invalid = dict(manifest, mode=mode, branch=branch, settings=dict(manifest["settings"], variant=variant))
        with pytest.raises(ValueError, match="Incompatible"):
            require_run_header(invalid, mode, branch)
    for path, value in [
        (("reflection_version",), 3),
        (("settings", "reflection_workspace"), "unknown"),
        (("settings", "revision_memory", "version"), True),
        (("settings", "revision_memory", "budget", "unit"), "tokens"),
        (("settings", "revision_memory", "budget", "limit"), 641),
    ]:
        invalid = deepcopy(manifest)
        node = invalid
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        invalid["config_sha256"] = checkpoint_identity(invalid)
        with pytest.raises(ValueError, match="Incompatible"):
            require_run_header(invalid, manifest["mode"], "trf")
    path = root / "input_snapshot.json"
    snapshot = load_json(path)
    snapshot["revision_prompt_pack"]["version"] = 2
    for missing in (False, True):
        if missing:
            del snapshot["revision_prompt_pack"]
        atomic_write_json(path, snapshot)
        before = files(root)
        with pytest.raises(ValueError, match="revision prompt pack"):
            runner.run(resume_args(), client_factory=no_client)
        assert files(root) == before


@pytest.mark.parametrize("variant", ["evidence", "evidence_answer", "all"])
def test_mixed_and_evidence_runs_validate_workspace_and_frozen_sources(fixture, variant):
    _, roots = fixture
    opts = mixed_args(roots, "--variant", variant, "--scope", "all", "--limit", "1")
    root = Path(runner.run(opts, client_factory=lambda **_: Client())["run_root"])
    path, frozen_path = root / "manifest.json", root / "input_snapshot.json"
    saved, snapshot = load_json(path), load_json(frozen_path)
    assert "revision_memory" not in saved["settings"] and "revision_prompt_pack" not in snapshot
    assert saved["settings"] == snapshot["interaction_settings"]
    if variant == "all":
        assert saved["settings"]["reflection_workspace"] == "latest"
        damaged = deepcopy(saved)
        del damaged["settings"]["reflection_workspace"]
        damaged["config_sha256"] = checkpoint_identity(damaged)
        atomic_write_json(path, damaged)
        with pytest.raises(ValueError, match="reflection workspace"):
            runner.run(resume_args(), client_factory=no_client)
    else:
        assert "reflection_workspace" not in saved["settings"]
        damaged = with_extra_field(saved, ("settings",), "reflection_workspace", "latest")
        atomic_write_json(path, damaged)
        with pytest.raises(ValueError, match="reflection_workspace"):
            runner.run(resume_args(), client_factory=no_client)
    for layer, field, value in [
        (("settings",), "revision_memory", revision_config()), (("settings",), "future", True),
        (("sources", "trf"), "parser_version", "old"), (("sources", "helpfulness"), "future", True),
    ]:
        damaged = with_extra_field(saved, layer, field, value)
        atomic_write_json(path, damaged)
        with pytest.raises(ValueError, match=field):
            runner.run(resume_args(), client_factory=no_client)
    atomic_write_json(path, saved)
    for key, value, error in [("revision_prompt_pack", revision_prompts.freeze_revision_pack(), "revision prompt pack"),
                              ("parser_version", "old", "snapshot fields"), ("future", 1, "snapshot fields")]:
        atomic_write_json(frozen_path, {**snapshot, key: value})
        with pytest.raises(ValueError, match=error):
            runner.run(resume_args(), client_factory=no_client)
    damaged = deepcopy(snapshot)
    damaged["interaction_settings"]["future"] = 1
    atomic_write_json(frozen_path, damaged)
    with pytest.raises(ValueError, match="future"):
        runner.run(resume_args(), client_factory=no_client)
    damaged = deepcopy(snapshot)
    damaged["sources"]["trf"]["prompt_schema"] = "old"
    atomic_write_json(frozen_path, damaged)
    with pytest.raises(ValueError, match="frozen source fields"):
        runner.run(resume_args(), client_factory=no_client)
    atomic_write_json(frozen_path, snapshot)
    assert not runner.run(resume_args(), client_factory=no_client)["has_errors"]


@pytest.mark.parametrize("variant", ["evidence", "evidence_answer", "multi_sample"])
def test_workspace_needs_reflection_even_on_implicit_resume(fixture, variant):
    project, _ = fixture
    with pytest.raises(SystemExit):
        resume_args("--variant", variant, "--reflection-workspace", "latest")
    with pytest.raises(SystemExit):
        runner.parse_args(["--run-id", "other", "--reaggregate-from", "experiment", *FOCUS])
    path = project / "output/trf_interaction/experiment/manifest.json"
    mode = "multi_sample" if variant == "multi_sample" else "trf_interaction"
    atomic_write_json(path, {"mode": mode, "settings": {"variant": variant}})
    with pytest.raises(ValueError, match="requires a self_reflection group"):
        runner.run(resume_args(*FOCUS), client_factory=no_client)


def test_mixed_memory_is_local_to_group_and_idx(fixture):
    _, roots = fixture
    opts = options(roots, True, 2, "--scope", "both", "--limit", "2")
    # Six evidence calls, then four requests each for all/1, all/2 and disagree/2.
    client = Client({12: PLAIN})
    assert not runner.run(opts, client_factory=lambda **_: client)["has_errors"]
    assert len(client.messages) == 18
    assert [i for i, m in enumerate(client.messages, 1)
            if "reflection_memory:" in m[1]["content"]] == [13, 14]


@pytest.mark.parametrize("mixed", [False, True])
def test_mismatched_baseline_fails_before_creating_run(fixture, mixed):
    project, roots = fixture
    path = roots["trf"] / "process.jsonl"
    rows = read_jsonl(path)
    rows[0]["responses"]["stage3"] = raw(PLAIN)
    atomic_write_jsonl(path, rows)
    publish_results(roots["trf"])
    with pytest.raises(ValueError, match="Baseline Stage 3"):
        runner.run(options(roots, mixed), client_factory=no_client)
    assert not (project / "output/trf_interaction/experiment").exists()


@pytest.mark.parametrize("bad_reply", ["bad JSON", TimeoutError("offline failure")])
def test_stage3_failure_preserves_current_evidence_and_memory_on_retry(fixture, bad_reply):
    _, roots = fixture
    client = Client({2: PLAIN, 3: '{"trfs":["SQL"]}', 4: bad_reply})
    result = runner.run(options(roots), client_factory=lambda **_: client)
    assert result["has_errors"] and len(client.messages) == 4
    failed = client.messages[-1]
    assert 'stage2: {"trfs": ["SQL"]}' in failed[1]["content"]
    assert "reflection_memory:" in failed[1]["content"]
    retry = Client({1: TAGGED})
    assert not runner.run(resume_args(), client_factory=lambda **_: retry)["has_errors"]
    assert retry.messages[0] == failed and len(retry.messages) == 3
    assert '"returned_to_round":0' in retry.messages[1][1]["content"]


@pytest.mark.parametrize("cues", ["not JSON", '{"trfs":[]}'])
def test_missing_cues_are_distinct_from_empty_and_only_allowed_at_baseline(fixture, cues):
    _, roots = fixture
    path = roots["trf"] / "process.jsonl"
    rows = read_jsonl(path)
    rows[0]["responses"]["stage2"] = raw(cues)
    atomic_write_jsonl(path, rows)
    publish_results(roots["trf"])
    client = Client({1: "not JSON"})
    result = runner.run(options(roots), client_factory=lambda **_: client)
    w = client.messages[0][1]["content"]
    assert ("stage2:" in w) == cues.startswith("{") and "stage3:" in w
    assert result["has_errors"] and len(client.messages) == 1
    retry = Client({2: PLAIN})
    assert not runner.run(resume_args(*FOCUS), client_factory=lambda **_: retry)["has_errors"]
    assert client.messages[0] == retry.messages[0]
    assert "reflection_memory" in retry.messages[2][1]["content"]


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("stop", [1, 2, 3, 4, 5, 6])
def test_replay_each_committed_stage_without_repeating_calls(fixture, monkeypatch, mixed, stop):
    project, roots = fixture
    opts = options(roots, mixed)
    offset = 2 if mixed else 0
    actions = {offset + 2: PLAIN, offset + 4: TAGGED, offset + 6: PLAIN}
    control = Client(actions)
    opts.run_id = "control"
    expected = Path(runner.run(opts, client_factory=lambda **_: control)["run_root"])
    opts.run_id = "experiment"
    client = Client(actions)
    append = checkpoint_log.append_jsonl

    def crash_after_append(path, event):
        append(path, event)
        if len(client.messages) == offset + stop:
            raise OSError("simulated crash")

    with monkeypatch.context() as mp:
        mp.setattr(checkpoint_log, "append_jsonl", crash_after_append)
        with pytest.raises(OSError, match="simulated crash"):
            runner.run(opts, client_factory=lambda **_: client)
    monkeypatch.setattr(revision_prompts, "render_template", no_client)
    actual = Path(runner.run(resume_args(), client_factory=lambda **_: client)["run_root"])
    assert actual == project / "output/trf_interaction/experiment"
    assert client.messages == control.messages
    assert read_jsonl(actual / ALL / "predictions.jsonl") == read_jsonl(expected / ALL / "predictions.jsonl")
    for name in ("usage_requests", "usage_all_attempts"):
        a, b = [load_json(root / "manifest.json") for root in (actual, expected)]
        assert (a["reflection_usage"] if mixed else a)[name] == (b["reflection_usage"] if mixed else b)[name]


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("n", [1, 3, 5])
def test_last_group_bad_committed_task_fails_before_repair(fixture, monkeypatch, mixed, n):
    project, roots = fixture
    opts = options(roots, mixed, 3, "--scope", "both", "--limit", "2",
                   "--helpfulness-run", str(roots["helpfulness"]))
    root = project / "output/trf_interaction/experiment"
    append = checkpoint_log.append_jsonl
    group = "self_reflection_disagree"

    def interrupt(path, event):
        append(path, event)
        if event["group"] == group and event["round"] == n // 2 + 1 and event["stage"] == "stage2":
            raise OSError("interrupt")

    # Two idx in the all group, then idx=2 in the disagree group.
    offset = (6 if mixed else 0) + 12
    client = Client({offset + 2: PLAIN, offset + 4: TAGGED})
    with monkeypatch.context() as mp:
        mp.setattr(checkpoint_log, "append_jsonl", interrupt)
        with pytest.raises(OSError, match="interrupt"):
            runner.run(opts, client_factory=lambda **_: client)
    path = root / checkpoint_log.UPDATES
    events = read_jsonl(path)
    last = events[-1]
    last.pop("checkpoint_sha256")
    last["stage3_prompt"] += "altered"
    events[-1] = bind_checkpoint(last, load_json(root / "manifest.json")["config_sha256"], group)
    atomic_write_jsonl(path, events)
    before = files(root)
    monkeypatch.setattr(runner, "require_credentials", no_client)
    with pytest.raises(ValueError, match=f"{group} idx=2 round={n // 2 + 1} stage3: Saved Stage 3"):
        runner.run(resume_args(), client_factory=no_client)
    assert files(root) == before
