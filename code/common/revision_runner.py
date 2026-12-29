"""Reflection workspace settings, frozen task validation and model-free preview."""

from common.io_utils import require
from common.revision_prompts import freeze_revision_pack, validate_revision_pack
from common.run_contract import revision_config, validate_revision_config

INTERACTION_SNAPSHOT_FIELDS = {
    "created_at", "limit", "source_query_count", "parameters", "sources", "records", "interaction_settings",
}


def resolve_workspace_settings(args, settings, snapshot):
    strategy = "latest" if args.reflection_workspace is None else args.reflection_workspace
    require(strategy in ("latest", "revision_focus"), "Unknown reflection workspace")
    settings["reflection_workspace"] = strategy
    if strategy == "revision_focus":
        settings["revision_memory"] = revision_config()
        snapshot["revision_prompt_pack"] = freeze_revision_pack()


def check_workspace_snapshot(settings, snapshot, *, fields):
    """Validate the complete snapshot shape before using frozen records."""
    strategy = settings.get("reflection_workspace")
    expected = set(fields)
    if settings.get("variant") in ("self_reflection", "all"):
        require(strategy in ("latest", "revision_focus"), "Missing or invalid reflection workspace")
    else:
        require("reflection_workspace" not in settings, "Unexpected reflection workspace")
    pack = None
    if strategy == "revision_focus":
        validate_revision_config(settings)
        expected.add("revision_prompt_pack")
        pack = snapshot.get("revision_prompt_pack") if isinstance(snapshot, dict) else None
        validate_revision_pack(pack)
    else:
        require("revision_memory" not in settings, "Unexpected revision memory")
        require(isinstance(snapshot, dict) and "revision_prompt_pack" not in snapshot,
                "Unexpected revision prompt pack")
    require(set(snapshot) == expected, "Invalid reflection snapshot fields")
    return pack


def validate_workspace_snapshot(args, settings, snapshot):
    strategy = settings.get("reflection_workspace")
    require(args.reflection_workspace in (None, strategy), "Resume reflection_workspace conflicts")
    fields = {"records"} if settings["variant"] == "self_reflection" else INTERACTION_SNAPSHOT_FIELDS
    return check_workspace_snapshot(settings, snapshot, fields=fields)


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
