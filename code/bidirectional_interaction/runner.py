"""Let TRF and Helpfulness refine their own predictions using the previous round's answers."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
from itertools import islice
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.run_contract import (  # noqa: E402
    check_identity, checked_checkpoint, checkpoint_identity,
    publish_result, read_baseline, require_run, track_progress,
)
from common.io_utils import (  # noqa: E402
    atomic_write_json, atomic_write_jsonl, indexed, load_json, redact_secrets, require,
    required_jsonl, resolve_project_path, utc_now, validate_run_id,
)
from common.qwen_runtime import (  # noqa: E402
    apply_resolved_provider, create_client, require_credentials, resolve_provider,
)
from common.reflection_render import empty_usage, normalized_usage  # noqa: E402
from common.skill_spans import parse_response_with_reconstruction  # noqa: E402
from bidirectional_interaction import checkpoints  # noqa: E402
from bidirectional_interaction.executor import InteractionPerformance, execute_interactions  # noqa: E402
from bidirectional_interaction.prompts import BRANCHES  # noqa: E402
from bidirectional_interaction.revision import (
    WORKSPACES,
    bidirectional_revision_preview,
    resolve_bidirectional_workspace_settings,
    validate_bidirectional_workspace_snapshot,
)
from bidirectional_interaction.sources import freeze_sources, input_digest  # noqa: E402
from bidirectional_interaction.state import QueryState  # noqa: E402
from bidirectional_interaction.usage import add_usage, usage_rows, usage_summary  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--trf-run", help="Completed TRF inference source directory")
    parser.add_argument("--helpfulness-run", help="Completed Helpfulness inference source directory")
    parser.add_argument("--interaction-rounds", type=int, help="Additional exchange rounds (default: 1)")
    parser.add_argument("--interaction-workspace", choices=WORKSPACES,
                        help="Workspace for new rounds (default: latest, inherited on resume)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1,
                        help="Maximum concurrent requests across both branches (default: 1)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)
    for key in ("interaction_rounds", "limit", "workers"):
        if getattr(args, key) is not None and getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if not args.resume and (not args.trf_run or not args.helpfulness_run):
        parser.error("New runs require both --trf-run and --helpfulness-run")
    return args


def _validate_resume_manifest(manifest):
    require_run(manifest, "bidirectional")
    settings = manifest["settings"]
    require(type(settings.get("interaction_rounds")) is int and settings["interaction_rounds"] >= 1,
            "Invalid interaction round count")
    require(settings.get("limit") is None or
            (type(settings["limit"]) is int and settings["limit"] > 0), "Invalid limit")
    for branch in BRANCHES:
        config = settings["branches"][branch]
        source = Path(manifest["sources"][branch]["path"]) / "manifest.json"
        provider = resolve_provider(config["model"], read_baseline(source.parent, branch) if source.is_file() else manifest)
        require(provider == manifest["provider"]["resolved"],
                f"Cannot resume {branch} with a different chat provider; use a new run-id")


def _progress(states, attempts):
    yield attempts
    for state in states:
        if state.rounds:
            previous = 2 * (len(state.rounds) - 1)
            for branch in BRANCHES:
                status = state.rounds[-1][branch]["status"]
                yield previous + (2 if status == "complete" else int(status != "pending"))


def _write_outputs(root, states, manifest, *, resume=False):
    # A checkpoint can be newer than every projection, including the manifest.
    rows = list(usage_rows(states, restoring=resume))
    track_progress(manifest, "bidirectional", _progress(states, len(rows)), restoring=resume)
    if resume:
        manifest["usage_summary"] = usage_summary(rows)
    # Validate the entire recovered usage stream before changing any files.
    if (root / checkpoints.UPDATES).exists():
        checkpoints.save_snapshot(root, states)
    publish_result(root, manifest, "statuses.jsonl", [state.status_record() for state in states])
    for branch in BRANCHES:
        publish_result(root, manifest, f"{branch}/predictions.jsonl", [
            {"idx": state.record["idx"], "sentence": state.record["sentence"],
             "prediction": state.prediction(branch)} for state in states])
    atomic_write_jsonl(root / "rounds.jsonl", [
        {"idx": state.record["idx"], "round": step["round"],
         "trf_prediction": step["trf"]["prediction"],
         "helpfulness_prediction": step["helpfulness"]["prediction"],
         "agrees": step["trf"]["prediction"] == step["helpfulness"]["prediction"]}
        for state in states for step in islice(state.rounds, state.completed_rounds)])
    atomic_write_jsonl(root / "usage.jsonl", rows)
    atomic_write_json(root / "manifest.json", manifest)


def _query_state(record, manifest, pack, checkpoint=None):
    settings = manifest["settings"]
    return QueryState(
        record, settings["interaction_rounds"], checkpoint, identity=manifest["config_sha256"],
        workspace_strategy=settings["interaction_workspace"], revision_pack=pack,
        revision_config=settings.get("revision_memory"))


def _prepare(args, preview):
    validate_run_id(args.run_id)
    require(not (preview and args.resume), "Offline preview does not accept --resume")
    base = PROJECT_ROOT / "output" / "bidirectional_interaction"
    root = (base / ".previews" if preview else base) / args.run_id
    if args.resume:
        manifest = load_json(root / "manifest.json")
        _validate_resume_manifest(manifest)
        require(manifest["run_id"] == args.run_id, "Run ID differs")
        for key in ("interaction_rounds", "limit"):
            require(getattr(args, key) is None or getattr(args, key) == manifest["settings"][key],
                    f"Resume {key} conflicts with frozen configuration")
        for branch in BRANCHES:
            arg = getattr(args, f"{branch}_run")
            require(arg is None or str(resolve_project_path(PROJECT_ROOT, arg).resolve()) ==
                    manifest["sources"][branch]["path"], "Resume source path conflicts")
        snapshot = load_json(root / "input_snapshot.json")
        pack = validate_bidirectional_workspace_snapshot(args, manifest["settings"], snapshot)
        records = indexed(snapshot["records"], "Frozen inputs")
        require(bool(records), "Empty frozen inputs")
        require(input_digest(snapshot["records"]) == manifest.get("input_sha256"), "Frozen inputs changed")
        saved = required_jsonl(root, "checkpoints.jsonl")
        require(saved.keys() == records.keys(), "Checkpoint queries differ from frozen inputs")
        identity = check_identity(manifest)
        states = {idx: _query_state(record, manifest, pack, checked_checkpoint(saved[idx], identity))
                  for idx, record in records.items()}
        checkpoints.replay_updates(root, states)
        for state in states.values():
            state.preflight()
        return root, manifest, list(states.values())
    if root.exists():
        raise FileExistsError(f"Run ID already exists: {root}. Use --resume or a new run-id.")
    rounds = 1 if args.interaction_rounds is None else args.interaction_rounds
    trf_root = resolve_project_path(PROJECT_ROOT, args.trf_run)
    helpfulness_root = resolve_project_path(PROJECT_ROOT, args.helpfulness_run)
    snapshot, branches, sources, provider = freeze_sources(trf_root, helpfulness_root, args.limit)
    settings = {"interaction_rounds": rounds, "limit": args.limit, "branches": branches}
    resolve_bidirectional_workspace_settings(args, settings, snapshot)
    manifest = {
        "mode": "bidirectional", "run_id": args.run_id, "settings": settings,
        "sources": sources, "input_sha256": input_digest(snapshot["records"]),
        "created_at": utc_now(), "status": "preview" if preview else "prepared",
        "usage_summary": usage_summary(),
    }
    apply_resolved_provider(manifest, provider)
    manifest["config_sha256"] = checkpoint_identity(manifest)
    pack = snapshot.get("revision_prompt_pack")
    states = [_query_state(record, manifest, pack) for record in snapshot["records"]]
    for state in states:
        state.preflight()
        state.prepare_round()
    track_progress(manifest, "bidirectional", _progress(states, 0))
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "input_snapshot.json", snapshot)
    checkpoints.save_snapshot(root, states)
    atomic_write_json(root / "manifest.json", manifest)
    return root, manifest, states


def _call(client, messages, sentence, generation, secrets):
    result = {"status": "complete", "content": None, "prediction": None, "error": None,
              "usage": empty_usage()}
    try:
        raw = client.chat(messages, temperature=float(generation["temperature"]),
                          max_tokens=int(generation["max_tokens"]))
    except Exception as error:
        result.update(status="request_error", error={
            "type": type(error).__name__, "message": redact_secrets(str(error), secrets)})
        return result
    try:
        require(isinstance(raw, dict), "Missing model response")
        result["usage"] = normalized_usage(raw.get("usage"))
        content = raw.get("content")
        require(isinstance(content, str), "Missing model response text")
        result["content"] = content
        result["prediction"], _ = parse_response_with_reconstruction(content, sentence)
    except (ValueError, TypeError) as error:
        result.update(status="format_error", error={
            "type": type(error).__name__, "message": redact_secrets(str(error), secrets)})
    return result


def _summary(root, manifest, states, preview=False):
    statuses = dict(Counter(state.status for state in states))
    return {"preview_root" if preview else "run_root": str(root), "status": manifest["status"],
            "interaction_rounds": manifest["settings"]["interaction_rounds"], "statuses": statuses,
            "planned_logical_calls": sum(state.record["eligible"] for state in states)
                                     * 2 * manifest["settings"]["interaction_rounds"],
            "has_errors": bool(statuses.keys() - ({"complete", "pending"} if preview else {"complete"})),
            **(bidirectional_revision_preview(manifest, states) if preview else {})}


def run(args, *, client_factory=None, progress=None, preview=False):
    root, manifest, states = _prepare(args, preview)
    _write_outputs(root, states, manifest, resume=args.resume)
    if preview:
        return _summary(root, manifest, states, preview=True)
    pending = [state for state in states if state.status not in ("complete", "skipped_source_invalid")]
    if pending:
        branch_settings = manifest["settings"]["branches"]
        provider = manifest["provider"]["resolved"]
        api_key, base_url = require_credentials(provider)
        stats = InteractionPerformance(args.workers)

        def new_client(branch):
            settings = branch_settings[branch]
            return create_client(
                api_key=api_key, base_url=base_url, model={**settings["model"], "provider": provider},
                generation=settings["generation"], client_factory=client_factory)

        def call(client, branch, messages, sentence):
            return _call(client, messages, sentence, branch_settings[branch]["generation"], [api_key])

        def record_usage(number, branch, usage):
            add_usage(manifest["usage_summary"], number, branch, usage)

        def refresh(*, interrupted=False):
            manifest["performance"] = stats.snapshot()
            if interrupted:
                _write_outputs(root, states, manifest)
            else:
                # Keep live counters visible without walking every sentence and round.
                atomic_write_json(root / "manifest.json", manifest)

        manifest["status"] = "running"
        manifest.pop("completed_at", None)
        manifest["performance"] = stats.snapshot()
        atomic_write_json(root / "manifest.json", manifest)
        execute_interactions(
            pending, stats=stats, new_client=new_client, call=call,
            save=partial(checkpoints.save_update, root), record_usage=record_usage,
            refresh=refresh, progress=progress)
        manifest["performance"] = stats.snapshot()
    manifest["status"] = ("completed" if all(state.status == "complete" for state in states)
                          else "completed_with_errors")
    manifest["completed_at"] = utc_now()
    if pending:
        _write_outputs(root, states, manifest)
    else:
        atomic_write_json(root / "manifest.json", manifest)
    return _summary(root, manifest, states)


def main(argv=None, *, preview=False):
    try:
        args = parse_args(argv)
        progress = None if args.no_progress else lambda message: print(
            f"[Bidirectional interaction] {message}", file=sys.stderr, flush=True)
        result = run(args, progress=progress, preview=preview)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(not preview and result["has_errors"])
    except Exception as error:
        print(f"Bidirectional interaction failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
