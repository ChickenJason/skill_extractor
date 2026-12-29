"""Opt-in v4 settings, frozen task validation and model-free preview."""

from common.io_utils import require
from common.revision_prompts import freeze_revision_pack, validate_revision_pack
from common.run_contract import REFLECTION_CHECKPOINT, REVISION_CHECKPOINT, revision_config


def resolve_workspace_settings(args, settings, snapshot):
    """Only an opt-in run changes the v3 settings and snapshot shape."""
    if args.reflection_workspace in (None, "latest"):
        return REFLECTION_CHECKPOINT
    require(args.reflection_workspace == "revision_focus", "Unknown reflection workspace")
    settings.update(reflection_workspace="revision_focus", revision_memory=revision_config())
    snapshot["revision_prompt_pack"] = freeze_revision_pack()
    return REVISION_CHECKPOINT


def validate_workspace_snapshot(args, settings, snapshot):
    """Check the run-wide pack. Each state checks its frozen tasks before publication."""
    strategy = settings.get("reflection_workspace", "latest")
    require(args.reflection_workspace in (None, strategy), "Resume reflection_workspace conflicts")
    if strategy == "latest":
        require("revision_prompt_pack" not in snapshot, "Unexpected revision prompt pack")
        return None
    pack = snapshot.get("revision_prompt_pack")
    require(strategy == "revision_focus" and isinstance(pack, dict), "Missing revision prompt pack")
    # New templates were checked at freeze time. Restored settings passed require_run_header.
    if args.resume:
        validate_revision_pack(pack)
    return pack


def revision_preview(manifest, groups):
    settings = manifest["settings"]
    if settings.get("reflection_workspace") != "revision_focus":
        return {}
    details = {"reflection_workspace": "revision_focus",
               "revision_memory": settings["revision_memory"],
               "revision_prompt_pack": "input_snapshot.json#revision_prompt_pack",
               "first_reflection_request": None}
    for group, states in groups.items():
        for state in states.values():
            if state.has_pending():
                prompt = state.next_prompt()
                details["first_reflection_request"] = {
                    "group": group, "idx": prompt["idx"], "round": prompt["round"],
                    "stage": prompt["stage"], "messages": prompt["messages"],
                }
                return details
    details["reflection_note"] = "No pending reflection requests"
    return details
