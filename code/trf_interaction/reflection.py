"""TRF reflection with a fixed prefix, latest structured results and stage checkpoints."""

import json

from common.reflection_checkpoints import load_groups
from common.reflection_state import ThreeStageReflection, reflection_material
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


def template_material(records, rounds):
    return reflection_material([
        (build_reflection_prefix(record),
         [build_reflection_prompts(record, n) for n in range(1, rounds + 1)])
        for record in records if record.get("reflection_prompts")
    ], {"trfs": ['"SQL"\n<term>']})


def run_reflection_step(client, prompt, generation, *, secrets=None):
    """Apply the TRF-specific Stage 2 gate after the shared request and Stage 3 parser."""
    result = request_step(client, prompt, generation, secrets=secrets)
    if result["status"] == "complete" and prompt["stage"] == "stage2":
        payload = _stage2_payload(result["content"])
        if payload is None:
            return {"status": "format_error", "error": {
                "stage": "stage2", "type": "ValueError",
                "message": "Expected exactly a trfs array of nonblank strings (or an empty array)",
            }}
        # Cues live in W. Commit the frozen Stage 3 task with this response.
        result["workspace_payload"] = payload
        result["stage3_prompt"] = prompt["stage3_template"]
    return result


class ReflectionState(ThreeStageReflection):
    def __init__(self, record, group, rounds, checkpoint=None):
        super().__init__(record, rounds, checkpoint, scheduled=schedule(record, group),
                         baseline=record["trf"]["prediction"], history_key="trf_history",
                         read_stage2=_stage2_payload)


def prepare_group_states(root, records, groups, rounds, manifest, *, resume=False):
    if not groups:
        return {}
    saved = load_groups(root, manifest, records, groups) if resume else {}
    return {
        g: {r["idx"]: ReflectionState(r, g, rounds, saved[g][r["idx"]] if saved else None)
            for r in records} for g in groups
    }


def has_errors(states):
    return any(s.status in ("pending", "request_error", "format_error") for s in states.values())

