"""Run the same frozen annotation sequence through both reflection branches."""

import json
from copy import deepcopy
from unittest.mock import Mock

import pytest
from common import reflection_executor, revision_memory, revision_prompts, revision_reflection
from common.reflection_runner import build_group_states, prepare_group_states
from common.run_contract import revision_config
from common.skill_spans import parse_stage3_with_annotation
from helpfulness_interaction import reflection as helpfulness
from trf_interaction import reflection as trf


def tagged(text):
    return json.dumps({"annotated_sentence": text})


def inputs(branch, baseline, rounds, count=1):
    sentence = baseline.replace("<skill>", "").replace("</skill>", "")
    prediction = parse_stage3_with_annotation(tagged(baseline), sentence)[0]
    history = [{"role": ("user", "assistant")[n % 2], "content": "fixed"} for n in range(4)]
    history[-1]["content"] = tagged(baseline)
    record = {"idx": 1, "sentence": sentence, "eligible": True,
              "initial_annotation": '{"has_skill":false,"skills":[]}'}
    if branch is trf:
        history[-3]["content"] = '{"trfs":[]}'
        record.update(trf_history=history, trf_eligible=True, disagrees=True,
                      trf={"prediction": prediction, "demonstrations": []})
        trf.freeze_prompts([record], rounds, [helpfulness.GROUP])
        return record, (helpfulness.GROUP, rounds)
    examples = [{"example_id": n, "sentence": "SQL", "skills": ["SQL"]} for n in range(1, count + 1)]
    history[-3]["content"] = json.dumps({"helpfulness": [
        {"example_id": item["example_id"], "score": 2, "reason": "Baseline."} for item in examples]})
    record.update(history=history, baseline_prediction=prediction, examples=examples)
    helpfulness.freeze_prompts(record, rounds)
    return record, (rounds,)


def config():
    return {"pack": revision_prompts.freeze_revision_pack(), "budget": revision_config()["budget"]}


@pytest.mark.parametrize("baseline,edit", [
    ("SQL SQL", "<skill>SQL</skill> SQL"),
    ("<skill>test</skill> and <skill>debug</skill>", "<skill>test and debug</skill>"),
    ("技" * 200, "<skill>" + "技" * 200 + "</skill>"),
])
def test_matching_annotations_give_identical_reviews_and_recovery(baseline, edit):
    cfg = config()
    traces = []
    for branch in (trf, helpfulness):
        record, args = inputs(branch, baseline, 3)
        state = branch.RevisionReflectionState(record, *args, **cfg)
        state.preflight()
        trace = []
        for number, annotation in enumerate((edit, baseline, baseline), 1):
            evidence = ({"trfs": ["term"]} if branch is trf else {"helpfulness": [
                {"example_id": 1, "score": number, "reason": "Rechecked."}]})
            for stage, content in (("stage2", json.dumps(evidence)), ("stage3", tagged(annotation))):
                prompt = state.next_prompt()
                restored = branch.RevisionReflectionState(record, *args, deepcopy(state.checkpoint()), **cfg)
                restored.preflight()
                assert restored.next_prompt() == prompt
                audit = branch.explain_revision_round(
                    record, state.responses, number, **cfg, stage3_prompts=state.stage3_prompts)
                assert prompt["messages"] == audit[stage + "_messages"]
                assert prompt["stage"] == stage and prompt["round"] == number
                base = record["reflection_prompts"][number - 1][stage].splitlines(keepends=True)
                if audit["focus"]:
                    base.insert(-1 if stage == "stage2" else -2, audit["focus"] + "\n")
                assert "".join(base) == prompt["messages"][-1]["content"]
                trace.append({k: v for k, v in audit.items()
                              if k not in ("stage2_messages", "stage3_messages", "stage3_task")})
                api = Mock()
                api.chat.return_value = {"content": content}
                result = branch.run_reflection_step(api, prompt, {"temperature": 0., "max_tokens": 1024})
                api.chat.assert_called_once()
                assert result["status"] == "complete"
                state.accept(result)
        assert state.prediction == parse_stage3_with_annotation(tagged(baseline), record["sentence"])[0]
        assert not state.history and state.next_prompt() is None
        assert trace[::2] == trace[1::2]
        assert trace[0]["candidate_count"] == 0
        assert trace[2]["candidate_count"] == 1
        assert trace[4]["candidates"][0]["returned_to_round"] == 0
        assert trace[4]["omitted_counts"]["budget"] == int(len(edit.encode("utf-8")) > 500)
        traces.append(trace)
    assert traces[0] == traces[1]


@pytest.mark.parametrize("branch", [trf, helpfulness])
def test_no_reparse_or_reselection_on_unchanged_rounds(monkeypatch, branch):
    record, args = inputs(branch, "SQL", 3)
    state = branch.RevisionReflectionState(record, *args, **config())
    parser = "_stage2_payload" if branch is trf else "parse_stage2"
    evidence = '{"trfs":[]}' if branch is trf else (
        '{"helpfulness":[{"example_id":1,"score":5,"reason":"Updated."}]}')
    read = Mock(wraps=getattr(branch, parser))
    parse = Mock(wraps=reflection_executor.parse_stage3_with_annotation)
    view = Mock(wraps=revision_reflection.render_round)
    monkeypatch.setattr(branch, parser, read)
    monkeypatch.setattr(reflection_executor, "parse_stage3_with_annotation", parse)
    monkeypatch.setattr(revision_reflection, "render_round", view)
    monkeypatch.setattr(revision_prompts, "select_changes", Mock(side_effect=AssertionError))
    monkeypatch.setattr(revision_memory, "detect_reversions", Mock(side_effect=AssertionError))
    state.preflight()
    for content in [evidence, tagged("SQL")] * 3:
        prompt = state.next_prompt()
        api = Mock()
        api.chat.return_value = {"content": content}
        state.accept(branch.run_reflection_step(api, prompt, {"temperature": 0., "max_tokens": 1024}))
    assert read.call_count == parse.call_count == view.call_count == 3
    assert state.status == "complete"


def test_validation_cache_is_local_to_snapshot_and_keeps_rating_constraints(monkeypatch):
    record, _ = inputs(trf, "SQL", 3)
    validate = Mock(wraps=revision_prompts.validate_task_fields)
    monkeypatch.setattr(revision_prompts, "validate_task_fields", validate)
    manifest = {"settings": {"reflection_workspace": "revision_focus", "revision_memory": revision_config()}}
    groups = [helpfulness.GROUP, "self_reflection_disagree"]
    pack = config()["pack"]
    prepare_group_states(
        None, [record], groups, 3, manifest, state_cls=trf.ReflectionState,
        revision_cls=trf.RevisionReflectionState, revision_pack=pack,
    )
    assert validate.call_count == 3
    record["reflection_prompts"][1]["unexpected"] = "extra"
    with pytest.raises(ValueError, match="Invalid frozen reflection prompts"):
        prepare_group_states(
            None, [record], groups, 3, manifest, state_cls=trf.ReflectionState,
            revision_cls=trf.RevisionReflectionState, revision_pack=pack,
        )

    first, _ = inputs(helpfulness, "SQL", 1)
    task = first["reflection_prompts"][0]
    task["stage2"] = task["stage2"].replace("Rate example IDs", "Rate each of the example IDs")
    second, _ = inputs(helpfulness, "SQL", 1, count=2)
    second.update(idx=2, reflection_prompts=deepcopy(first["reflection_prompts"]))
    with pytest.raises(ValueError, match="idx=2 .*rating constraints"):
        build_group_states(
            [first, second], [helpfulness.GROUP], 1, manifest, state_cls=helpfulness.ReflectionState,
            revision_cls=helpfulness.RevisionReflectionState, revision_pack=pack,
        )


def test_empty_review_still_checks_budget_and_produces_offline_audit():
    record, _ = inputs(helpfulness, "SQL", 1, count=0)
    tasks = record["reflection_prompts"][0]
    cfg = config()
    with pytest.raises(ValueError, match="budget"):
        revision_prompts.render_round(tasks, [], cfg["pack"], {"unit": "tokens", "limit": 640})
    audit = helpfulness.explain_revision_round(record, [], 1, **cfg)
    assert audit["added_bytes"] == {"stage2": 0, "stage3": 0}
    assert audit["candidate_count"] == audit["selected_count"] == 0
    assert audit["omitted"] == [] and audit["focus"] == audit["memory_line"] == ""
