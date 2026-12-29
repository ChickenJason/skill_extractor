"""TRF reflection with a fixed prefix, latest structured results and stage checkpoints."""

import json

from common.io_utils import require
from common.reflection_checkpoints import load_groups
from common.reflection_state import TwoStageReflection
from common.revision_reflection import RevisionWorkspaceMixin, explain_revision_round as _explain_round
from trf_interaction.AskQwen_interaction import run_reflection_step as request_step
from trf_interaction.core import build_reflection_prefix, build_reflection_prompts, schedule


def _stage2_payload(content):
    try:
        value = json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(value, dict) or set(value) != {"trfs"} or not isinstance(value["trfs"], list):
        return None
    if any(not isinstance(item, str) or not item.strip() for item in value["trfs"]):
        return None
    return {"trfs": value["trfs"]}


def freeze_prompts(records, rounds, selected_groups):
    for record in records:
        active = rounds and any(schedule(record, group) == "pending" for group in selected_groups)
        record["reflection_prefix"] = build_reflection_prefix(record) if active else ""
        record["reflection_prompts"] = [
            build_reflection_prompts(record, number) for number in range(1, rounds + 1)
        ] if active else []


def _read_stage2_reply(content):
    payload = _stage2_payload(content)
    require(payload is not None, "Expected exactly a trfs array of nonblank strings (or an empty array)")
    return payload


def run_reflection_step(client, prompt, generation, *, secrets=None):
    return request_step(client, prompt, generation, secrets=secrets, read_stage2=_read_stage2_reply)


class ReflectionState(TwoStageReflection):
    def __init__(self, record, group, rounds, checkpoint=None, *, validate_tasks=None):
        super().__init__(record, rounds, checkpoint, scheduled=schedule(record, group),
                         baseline=record["trf"]["prediction"], history_key="trf_history",
                         read_stage2=_stage2_payload, validate_tasks=validate_tasks)


class RevisionReflectionState(RevisionWorkspaceMixin, ReflectionState):
    """TRF evidence and scheduling with the shared revision workspace."""


def explain_revision_round(record, responses, round_number, pack, budget, *, stage3_prompts=None):
    return _explain_round(record, responses, round_number, pack, budget,
                          baseline=record["trf_history"], baseline_prediction=record["trf"]["prediction"],
                          read_stage2=_stage2_payload, stage3_prompts=stage3_prompts)


def prepare_group_states(root, records, groups, rounds, manifest, *, resume=False, revision_pack=None):
    if not groups:
        return {}
    settings = manifest["settings"]
    revision = settings.get("reflection_workspace", "latest") == "revision_focus"
    saved = load_groups(root, manifest, records, groups) if resume else {}
    states = {}
    validate_tasks = RevisionReflectionState.task_validator() if revision else None
    for group in groups:
        states[group] = {}
        for record in records:
            idx = record["idx"]
            checkpoint = saved[group][idx] if saved else None
            if not revision:
                states[group][idx] = ReflectionState(record, group, rounds, checkpoint)
                continue
            states[group][idx] = RevisionReflectionState.prepare(
                record, group, rounds, group_name=group, checkpoint=checkpoint,
                pack=revision_pack, budget=settings["revision_memory"]["budget"],
                validate_tasks=validate_tasks)
    return states


def has_errors(states):
    return any(s.status in ("pending", "request_error", "format_error") for s in states.values())

