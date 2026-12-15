"""TRF reflection with a fixed prefix, latest structured results and stage checkpoints."""

import json

from common.run_contract import require_run
from common.io_utils import read_jsonl
from common.reflection_checkpoints import publish_groups, replay_stages
from common.reflection_state import ThreeStageReflection, reflection_material, validate_reflection_metadata
from trf_interaction.AskQwen_interaction import run_reflection_step as request_step
from trf_interaction.core import build_reflection_prefix, build_reflection_prompts, schedule
from trf_interaction.sources import indexed, require

CHECKPOINT_VERSION = 2


def validate_reflection_manifest(manifest, *, mixed):
    """Reject incompatible runs before reading their snapshots or projecting outputs."""
    require_run(manifest, "trf_interaction" if mixed else "self_reflection", "trf")
    version = manifest.get("reflection_checkpoint_version" if mixed else "reflection_version")
    require(type(version) is int and version == CHECKPOINT_VERSION,
            "Unsupported reflection checkpoint format. Use a new run-id.")
    validate_reflection_metadata(manifest, mixed=mixed)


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
    ])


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


def load_states(root, records, group):
    path = root / group / "checkpoints.jsonl"
    require(path.is_file(), f"Missing reflection checkpoint: {group}")
    saved = indexed(read_jsonl(path), "reflection checkpoints")
    require(saved.keys() == indexed(records, "frozen reflection queries").keys() and bool(saved),
            "Reflection checkpoint queries differ from frozen inputs")
    return saved


def prepare_group_states(root, records, groups, rounds, *, resume_manifest=None):
    """Validate every resumed group and usage before rebuilding any files."""
    if not groups:
        return {}
    saved = {g: load_states(root, records, g) for g in groups} if resume_manifest is not None else {}
    if saved:
        replay_stages(root, resume_manifest, saved)
    states = {
        g: {r["idx"]: ReflectionState(r, g, rounds, saved[g][r["idx"]] if saved else None)
            for r in records} for g in groups
    }
    publish_groups(root, states, resume_manifest, recovering=resume_manifest is not None)
    return states


def has_errors(states):
    return any(s.status in ("pending", "request_error", "format_error") for s in states.values())

