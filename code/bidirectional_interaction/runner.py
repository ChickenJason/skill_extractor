"""Run cumulative, synchronous TRF/Helpfulness prediction exchange."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.io_utils import (  # noqa: E402
    atomic_write_json, atomic_write_jsonl, load_json, redact_secrets,
    resolve_project_path, utc_now, validate_run_id,
)
from common.qwen_runtime import (  # noqa: E402
    apply_resolved_provider, create_client, require_credentials,
    require_resume_provider, resolve_provider,
)
from common.skill_spans import PARSER_VERSION, parse_response_with_reconstruction  # noqa: E402
from bidirectional_interaction.prompts import BRANCHES, PROMPT_VERSION, require  # noqa: E402
from bidirectional_interaction.sources import (  # noqa: E402
    freeze_sources, indexed, required_jsonl, validate_record, validate_settings,
)
from bidirectional_interaction.state import QueryState, pair_complete  # noqa: E402

SCHEMA_VERSION = 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--trf-run", help="Completed TRF inference source directory")
    parser.add_argument("--helpfulness-run", help="Completed Helpfulness inference source directory")
    parser.add_argument("--interaction-rounds", type=int, help="Additional exchange rounds (default: 1)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)
    for key in ("interaction_rounds", "limit"):
        if getattr(args, key) is not None and getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if not args.resume and (not args.trf_run or not args.helpfulness_run):
        parser.error("New runs require both --trf-run and --helpfulness-run")
    return args


def _validate_manifest(manifest):
    require(manifest.get("schema_version") == SCHEMA_VERSION
            and manifest.get("prompt_version") == PROMPT_VERSION
            and manifest.get("parser_version") == PARSER_VERSION
            and manifest.get("mode") == "bidirectional",
            "Unsupported interaction version; use a new run-id")
    settings = manifest["settings"]
    require(type(settings.get("interaction_rounds")) is int and settings["interaction_rounds"] >= 1,
            "Invalid interaction round count")
    require(settings.get("limit") is None or
            (type(settings["limit"]) is int and settings["limit"] > 0), "Invalid limit")
    require(set(settings["branches"]) == set(BRANCHES) and set(manifest["sources"]) == set(BRANCHES),
            "Missing branch configuration")
    for branch in BRANCHES:
        validate_settings(settings["branches"][branch])


def _save_checkpoints(root, states):
    # Commit first. All other output files are projections that resume can repair.
    atomic_write_jsonl(root / "checkpoints.jsonl", [state.checkpoint() for state in states])


def _write_outputs(root, states):
    atomic_write_jsonl(root / "statuses.jsonl", [state.status_record() for state in states])
    for branch in BRANCHES:
        atomic_write_jsonl(root / branch / "predictions.jsonl", [
            {"idx": state.record["idx"], "sentence": state.record["sentence"],
             "prediction": state.prediction(branch)} for state in states])
    atomic_write_jsonl(root / "rounds.jsonl", [
        {"idx": state.record["idx"], "round": step["round"],
         "trf_prediction": step["trf"]["prediction"],
         "helpfulness_prediction": step["helpfulness"]["prediction"],
         "agrees": step["trf"]["prediction"] == step["helpfulness"]["prediction"]}
        for state in states for step in state.rounds if pair_complete(step)])


def _prepare(args, preview):
    validate_run_id(args.run_id)
    require(not (preview and args.resume), "Offline preview does not accept --resume")
    base = PROJECT_ROOT / "output" / "bidirectional_interaction"
    root = (base / ".previews" if preview else base) / args.run_id
    if args.resume:
        manifest = load_json(root / "manifest.json")
        _validate_manifest(manifest)
        require(manifest["run_id"] == args.run_id, "Run ID differs")
        source_providers = {}
        for branch in BRANCHES:
            source_manifest = Path(manifest["sources"][branch]["path"]) / "manifest.json"
            if source_manifest.is_file():
                source_providers[branch] = resolve_provider(
                    manifest["settings"]["branches"][branch]["model"],
                    load_json(source_manifest),
                )
        if source_providers:
            if len(set(source_providers.values())) != 1:
                raise ValueError(
                    "Bidirectional branches must use the same chat provider; "
                    f"got {source_providers}"
                )
            require_resume_provider(manifest, next(iter(source_providers.values())))
        for key in ("interaction_rounds", "limit"):
            require(getattr(args, key) is None or getattr(args, key) == manifest["settings"][key],
                    f"Resume {key} conflicts with frozen configuration")
        for branch in BRANCHES:
            arg = getattr(args, f"{branch}_run")
            require(arg is None or str(resolve_project_path(PROJECT_ROOT, arg).resolve()) ==
                    manifest["sources"][branch]["path"], "Resume source path conflicts")
        snapshot = load_json(root / "input_snapshot.json")
        records = snapshot["records"]
        indexed_records = indexed(records, "Frozen inputs")
        require(bool(records), "Empty frozen inputs")
        for record in records:
            validate_record(record)
        saved = required_jsonl(root, "checkpoints.jsonl")
        require(saved.keys() == indexed_records.keys(), "Checkpoint queries differ from frozen inputs")
        states = [QueryState(record, manifest["settings"]["interaction_rounds"], saved[record["idx"]])
                  for record in sorted(records, key=lambda row: row["idx"])]
        return root, manifest, states
    if root.exists():
        raise FileExistsError(f"Run ID already exists: {root}. Use --resume or a new run-id.")
    require(args.trf_run and args.helpfulness_run, "New runs require both inference sources")
    rounds = 1 if args.interaction_rounds is None else args.interaction_rounds
    trf_root = resolve_project_path(PROJECT_ROOT, args.trf_run)
    helpfulness_root = resolve_project_path(PROJECT_ROOT, args.helpfulness_run)
    snapshot, branches, sources = freeze_sources(trf_root, helpfulness_root, args.limit)
    manifest = {
        "schema_version": SCHEMA_VERSION, "mode": "bidirectional", "run_id": args.run_id,
        "prompt_version": PROMPT_VERSION, "parser_version": PARSER_VERSION,
        "settings": {"interaction_rounds": rounds, "limit": args.limit, "branches": branches},
        "sources": sources, "created_at": utc_now(), "status": "preview" if preview else "prepared",
    }
    source_providers = {
        branch: resolve_provider(branches[branch]["model"], load_json(root / "manifest.json"))
        for branch, root in (("trf", trf_root), ("helpfulness", helpfulness_root))
    }
    if len(set(source_providers.values())) != 1:
        raise ValueError(
            "Bidirectional branches must use the same chat provider; "
            f"got {source_providers}"
        )
    apply_resolved_provider(manifest, next(iter(source_providers.values())))
    _validate_manifest(manifest)
    states = [QueryState(record, rounds) for record in snapshot["records"]]
    for state in states:
        state.prepare_round()
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "input_snapshot.json", snapshot)
    _save_checkpoints(root, states)
    atomic_write_json(root / "manifest.json", manifest)
    return root, manifest, states


def _call(client, messages, sentence, generation, secrets):
    result = {"status": "complete", "content": None, "prediction": None, "error": None}
    try:
        raw = client.chat(deepcopy(messages), temperature=float(generation["temperature"]),
                          max_tokens=int(generation["max_tokens"]))
    except Exception as error:
        result.update(status="request_error", error={
            "type": type(error).__name__, "message": redact_secrets(str(error), secrets)})
        return result
    try:
        content = raw.get("content") if isinstance(raw, dict) else None
        require(isinstance(content, str), "Missing model response text")
        result["content"] = content
        result["prediction"], _ = parse_response_with_reconstruction("stage3", content, sentence)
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
            "has_errors": any(state.status not in (("complete", "pending") if preview else ("complete",))
                              for state in states)}


def run(args, *, client_factory=None, progress=None, preview=False):
    root, manifest, states = _prepare(args, preview)
    _write_outputs(root, states)
    if preview:
        return _summary(root, manifest, states, preview=True)
    pending = [state for state in states if state.status not in ("complete", "skipped_source_invalid")]
    if pending:
        branch_settings = manifest["settings"]["branches"]
        providers = {
            branch: resolve_provider(settings["model"], manifest)
            for branch, settings in branch_settings.items()
        }
        if len(set(providers.values())) != 1:
            raise ValueError(
                "Bidirectional branches must use the same chat provider; "
                f"got {providers}"
            )
        provider = next(iter(providers.values()))
        apply_resolved_provider(manifest, provider)
        api_key, base_url = require_credentials(provider)
        clients = {}
        manifest["status"] = "running"
        atomic_write_json(root / "manifest.json", manifest)
        for state in pending:
            while state.status != "complete":
                if state.prepare_round():
                    _save_checkpoints(root, states)
                for branch in BRANCHES:
                    step = state.rounds[-1]
                    if step[branch]["status"] == "complete":
                        continue
                    settings = branch_settings[branch]
                    if branch not in clients:
                        client_model = {**settings["model"], "provider": provider}
                        clients[branch] = create_client(
                            api_key=api_key, base_url=base_url, model=client_model,
                            generation=settings["generation"], client_factory=client_factory)
                    if progress:
                        progress(f"idx={state.record['idx']} round={step['round']}/"
                                 f"{state.total_rounds} {branch} requesting...")
                    result = _call(clients[branch], state.messages(branch), state.record["sentence"],
                                   settings["generation"], [api_key])
                    state.accept(branch, result)
                    _save_checkpoints(root, states)
                    _write_outputs(root, states)
                    if progress:
                        progress(f"idx={state.record['idx']} round={step['round']} "
                                 f"{branch} status={result['status']}")
                # A failed side does not block the other side, but blocks the next round.
                if not pair_complete(state.rounds[-1]):
                    break
    manifest["status"] = ("completed" if all(state.status == "complete" for state in states)
                          else "completed_with_errors")
    manifest["completed_at"] = utc_now()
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
