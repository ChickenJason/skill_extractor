"""Prepare and resume standalone reflection runs for either inference branch."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from common.io_utils import (
    atomic_write_json,
    load_json,
    require,
    resolve_project_path,
    validate_run_id,
)
from common.qwen_runtime import (
    apply_resolved_provider,
    check_resume_request,
    inherited_request,
    require_resume_provider,
    validate_settings,
)
from common.reflection_checkpoints import load_groups, publish_groups
from common.reflection_executor import execute_reflections
from common.reflection_render import empty_usage
from common.reflection_state import validate_reflection_metadata
from common.revision_runner import (
    resolve_workspace_settings,
    revision_preview,
    validate_workspace_snapshot,
)
from common.run_contract import (
    check_interaction_inputs,
    checkpoint_identity,
    interaction_input_digest,
    read_baseline,
    require_run,
)


@dataclass(frozen=True)
class BranchSpec:
    name: str
    label: str
    groups: Callable[[str], list[str]]
    source_records: Callable[[dict[str, tuple[Path, dict]], int | None, int, list[str]], list[dict]]
    state_cls: type
    revision_cls: type
    peer: str | None = None

    def sources(self, scope):
        return (self.name, self.peer) if self.peer and scope != "all" else (self.name,)


def build_group_states(records, groups, rounds, manifest, *, state_cls, revision_cls,
                       saved=None, revision_pack=None):
    """Build all states in memory, sharing one task validator across the snapshot."""
    settings = manifest["settings"]
    revision = settings["reflection_workspace"] == "revision_focus"
    validate_tasks = revision_cls.task_validator() if revision else None
    states = {}
    for group in groups:
        states[group] = {}
        args = state_cls.group_args(group, rounds)
        for record in records:
            idx = record["idx"]
            checkpoint = saved[group][idx] if saved is not None else None
            if revision:
                state = revision_cls.prepare(
                    record, *args, group_name=group, checkpoint=checkpoint, pack=revision_pack,
                    budget=settings["revision_memory"]["budget"], validate_tasks=validate_tasks,
                )
            else:
                state = state_cls(record, *args, checkpoint=checkpoint)
            states[group][idx] = state
    return states


def prepare_group_states(root, records, groups, rounds, manifest, *, state_cls, revision_cls,
                         resume=False, revision_pack=None):
    """Replay all groups before preflight, without publishing partially validated states."""
    if not groups:
        return {}
    saved = load_groups(root, manifest, records, groups) if resume else None
    return build_group_states(
        records, groups, rounds, manifest, state_cls=state_cls, revision_cls=revision_cls,
        saved=saved, revision_pack=revision_pack,
    )


def _resume(branch, args, project_root, root, saved_manifest):
    manifest = saved_manifest if saved_manifest is not None else load_json(root / "manifest.json")
    require_run(manifest, "self_reflection", branch.name)
    validate_reflection_metadata(manifest)
    require(manifest["run_id"] == args.run_id, "Run ID differs")
    settings = manifest["settings"]
    selected = branch.groups(settings["scope"])
    require(manifest.get("groups") == selected, "Resume group list differs")
    check_resume_request(args, settings, "variant", "scope", "reflection_rounds")
    parents = []
    for name in branch.sources(settings["scope"]):
        requested = getattr(args, f"{name}_run")
        saved_path = manifest["sources"][name]["path"]
        require(requested is None or str(resolve_project_path(project_root, requested).resolve()) == saved_path,
                "Resume source path conflicts")
        source = Path(saved_path)
        if (source / "manifest.json").is_file():
            parents.append(read_baseline(source, name))
    if parents:
        require_resume_provider(manifest, settings["model"], *parents)
    return manifest, load_json(root / "input_snapshot.json"), selected


def _new_run(branch, args, project_root, preview):
    require(args.limit is None or args.limit > 0, "--limit must be positive")
    rounds = 1 if args.reflection_rounds is None else args.reflection_rounds
    require(type(rounds) is int and rounds >= 0, "--reflection-rounds must be nonnegative")
    scope = args.scope or "all"
    selected = branch.groups(scope)
    sources = {}
    for name in branch.sources(scope):
        requested = getattr(args, f"{name}_run")
        require(requested is not None, f"New runs require --{name}-run")
        source = resolve_project_path(project_root, requested).resolve()
        sources[name] = (source, read_baseline(source, name))
    parent = sources[branch.name][1]
    model, generation = inherited_request(parent["settings"], args)
    settings = {"variant": "self_reflection", "scope": scope, "limit": args.limit,
                "reflection_rounds": rounds, "model": model, "generation": generation}
    validate_settings(settings)
    records = branch.source_records(sources, args.limit, rounds, selected)
    snapshot = {"records": records}
    resolve_workspace_settings(args, settings, snapshot)
    manifest = {
        "branch": branch.name, "mode": "self_reflection", "run_id": args.run_id,
        "groups": selected,
        "input_sha256": interaction_input_digest(records), "settings": settings,
        "sources": {name: {"path": str(path)} for name, (path, _) in sources.items()},
        "status": "preview" if preview else "prepared",
        "usage_all_attempts": empty_usage(), "usage_requests": [],
    }
    apply_resolved_provider(manifest, model, parent)
    manifest["config_sha256"] = checkpoint_identity(manifest)
    return manifest, snapshot, selected


def prepare_reflection(branch, args, project_root, preview, saved_manifest=None):
    validate_run_id(args.run_id)
    base = project_root / "output" / f"{branch.name}_interaction"
    root = (base / ".previews" if preview else base) / args.run_id
    if args.resume:
        require(not preview, "Offline preview does not accept --resume")
        manifest, snapshot, selected = _resume(branch, args, project_root, root, saved_manifest)
    else:
        if root.exists():
            raise FileExistsError(f"Run ID already exists: {root}. Use --resume or a new run-id.")
        manifest, snapshot, selected = _new_run(branch, args, project_root, preview)
    settings = manifest["settings"]
    pack = validate_workspace_snapshot(args, settings, snapshot)
    records = snapshot["records"]
    if args.resume:
        check_interaction_inputs(manifest, records)
    states = prepare_group_states(
        root, records, selected, settings["reflection_rounds"], manifest,
        state_cls=branch.state_cls, revision_cls=branch.revision_cls,
        resume=args.resume, revision_pack=pack,
    )
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
        atomic_write_json(root / "input_snapshot.json", snapshot)
    publish_groups(root, states, manifest, recovering=args.resume)
    return root, manifest, states


def run_reflection(branch, args, *, project_root, credentials, run_step, client_factory=None,
                   progress=None, preview=False, saved_manifest=None):
    root, manifest, states = prepare_reflection(branch, args, project_root, preview, saved_manifest)
    if preview:
        return {"preview_root": str(root), "status": "preview", **revision_preview(manifest, states)}
    if progress:
        queries = len(next(iter(states.values())))
        summary = (f"groups={len(states)} queries={queries} "
                   f"rounds={manifest['settings']['reflection_rounds']} output={root}")
        progress(f"{branch.label} reflection: {summary}")
    failed = execute_reflections(
        root, manifest, states, workers=args.workers if args.workers is not None else 1,
        credentials=credentials, client_factory=client_factory, run_step=run_step, progress=progress,
    )
    if progress:
        progress(f"{branch.label} reflection finished: {manifest['status']} {summary}")
    return {"run_root": str(root), "status": manifest["status"], "has_errors": failed}
