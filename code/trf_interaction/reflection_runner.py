"""Standalone TRF reflection inputs and the serial reflection loop for mixed runs."""

from pathlib import Path

from common.skill_spans import PARSER_VERSION
from common.inference_conversation import baseline_history
from common.run_contract import (
    RUN_SCHEMA, baseline_prompts, check_interaction_inputs,
    checkpoint_identity, interaction_input_digest, published_result, read_baseline, require_run,
)
from common.reflection_state import validate_reflection_metadata
from common.revision_runner import resolve_workspace_settings, revision_preview, validate_workspace_snapshot
from common.io_utils import (
    atomic_write_json, indexed, load_json, require, resolve_project_path,
)
from common.qwen_runtime import (
    apply_resolved_provider, check_resume_request, inherited_request, require_credentials, require_resume_provider, validate_settings,
)
from common.reflection_executor import execute_reflections
from common.checkpoint_log import CheckpointLog
from common.failed_responses import FailedResponses
from common.reflection_checkpoints import commit_stage, publish_groups
from common.reflection_render import empty_usage
from trf_interaction.core import groups, schedule, span_keys
from trf_interaction.reflection import (
    freeze_prompts, prepare_group_states,
    run_reflection_step,
)


def _source_records(trf_root, peer_root, limit, rounds, scope, manifest, peer_manifest):
    predictions = published_result(trf_root, manifest, "predictions.jsonl")
    statuses = published_result(trf_root, manifest, "statuses.jsonl")
    require(bool(predictions), "Empty TRF source")
    selected = groups("self_reflection", scope)
    peer_predictions = published_result(peer_root, peer_manifest, "predictions.jsonl") if peer_root else {}
    peer_statuses = published_result(peer_root, peer_manifest, "statuses.jsonl") if peer_root else {}
    records = []
    for idx in sorted(predictions)[:limit]:
        query = predictions[idx]
        sentence = query["sentence"]
        require(isinstance(sentence, str) and sentence.strip(), "Missing target sentence")
        require(idx in statuses, f"Missing TRF source status idx={idx}")
        valid = statuses[idx]["status"] == "complete"
        common_valid, disagrees = False, None
        if peer_root:
            require(idx in peer_predictions and idx in peer_statuses, f"Missing peer record idx={idx}")
            require(peer_predictions[idx]["sentence"] == sentence, f"Peer sentence differs idx={idx}")
            common_valid = valid and peer_statuses[idx]["status"] == "complete"
            if common_valid:
                disagrees = span_keys(query["prediction"]) != span_keys(peer_predictions[idx]["prediction"])
        records.append({"idx": idx, "sentence": sentence, "trf_eligible": valid,
                        "eligible": common_valid, "disagrees": disagrees, "trf_history": [],
                        "trf": {"prediction": query["prediction"]}})
    # Resolve scheduling first. Zero rounds and skipped queries need only baseline outputs.
    active = [r for r in records if rounds and any(schedule(r, g) == "pending" for g in selected)]
    if active:
        process = published_result(trf_root, manifest, "process.jsonl")
        prompts = indexed(baseline_prompts(trf_root, manifest), "TRF prompts")
        for record in active:
            idx = record["idx"]
            require(idx in prompts and idx in process, f"Missing original TRF conversation idx={idx}")
            require(prompts[idx]["sentence"] == record["sentence"], f"TRF prompt sentence differs idx={idx}")
            responses = process[idx]["responses"]
            record["trf_history"] = baseline_history(prompts[idx]["prompts"], responses)
            record["initial_annotation"] = responses["stage1"]["content"]
            record["trf"]["demonstrations"] = [
                {"sentence": demo["sentence"], "trfs": [{"word": t["word"]} for t in demo["trfs"]]}
                for demo in process[idx]["retrieval"]["demonstrations"]
            ]
    freeze_prompts(records, rounds, selected)
    return records


def prepare(args, project_root, preview, saved_manifest):
    base = project_root / "output/trf_interaction"
    root = (base / ".previews" if preview else base) / args.run_id
    def path(value):
        return resolve_project_path(project_root, value).resolve()
    if args.resume:
        require(not preview, "Offline preview does not accept --resume")
        manifest = require_run(saved_manifest, "self_reflection", "trf")
        validate_reflection_metadata(manifest)
        require(manifest["run_id"] == args.run_id, "Run ID differs")
        settings = manifest["settings"]
        validate_settings(settings)
        require(settings["variant"] == "self_reflection", "Not a standalone reflection run")
        require(manifest["groups"] == groups("self_reflection", settings["scope"]), "Resume group list differs")
        check_resume_request(args, settings, "variant", "scope", "reflection_rounds")
        for name, branch in (("trf_run", "trf"), ("helpfulness_run", "helpfulness")):
            if branch == "helpfulness" and settings["scope"] == "all":
                continue
            requested = getattr(args, name)
            require(requested is None or str(path(requested)) == manifest["sources"].get(branch, {}).get("path"),
                    "Resume source path conflicts")
        source_manifests = []
        for branch in ("trf", "helpfulness"):
            raw = manifest["sources"].get(branch, {}).get("path")
            if not raw:
                continue
            source_manifest = Path(raw) / "manifest.json"
            if source_manifest.is_file():
                source_manifests.append(read_baseline(Path(raw), branch))
        if source_manifests:
            require_resume_provider(manifest, settings["model"], *source_manifests)
        snapshot = load_json(root / "input_snapshot.json")
        pack = validate_workspace_snapshot(args, settings, snapshot)
        records = snapshot["records"]
        check_interaction_inputs(manifest, records)
        states = prepare_group_states(root, records, manifest["groups"], settings["reflection_rounds"],
                                      manifest, resume=True, revision_pack=pack)
        publish_groups(root, states, manifest, recovering=True)
        return root, manifest, states
    require(args.trf_run is not None, "New runs require --trf-run")
    require(args.limit is None or args.limit > 0, "--limit must be positive")
    rounds = 1 if args.reflection_rounds is None else args.reflection_rounds
    require(type(rounds) is int and rounds >= 0, "--reflection-rounds must be nonnegative")
    if root.exists():
        raise FileExistsError(f"Run ID already exists: {root}. Use --resume or a new run-id.")
    scope = args.scope or "all"
    selected = groups("self_reflection", scope)
    require(scope == "all" or args.helpfulness_run is not None, "Disagreement scope requires --helpfulness-run")
    trf_root = path(args.trf_run)
    peer_root = path(args.helpfulness_run) if scope != "all" else None
    source_manifest = read_baseline(trf_root, "trf")
    peer_manifest = read_baseline(peer_root, "helpfulness") if peer_root else None
    inherited = source_manifest["settings"]
    model, generation = inherited_request(inherited, args)
    validate_settings({"model": model, "generation": generation})
    records = _source_records(trf_root, peer_root, args.limit, rounds, scope, source_manifest, peer_manifest)
    manifest = {"mode": "self_reflection", "run_id": args.run_id,
                "schema_version": RUN_SCHEMA, "parser_version": PARSER_VERSION, "branch": "trf",
                "input_sha256": interaction_input_digest(records),
                "status": "preview" if preview else "prepared", "groups": selected,
                "settings": {"variant": "self_reflection", "scope": scope, "limit": args.limit,
                             "reflection_rounds": rounds, "model": model, "generation": generation},
                "sources": {"trf": {"path": str(trf_root)}},
                "usage_all_attempts": empty_usage(), "usage_requests": []}
    if peer_root:
        manifest["sources"]["helpfulness"] = {"path": str(peer_root)}
    snapshot = {"records": records}
    manifest["reflection_version"] = resolve_workspace_settings(args, manifest["settings"], snapshot)
    pack = validate_workspace_snapshot(args, manifest["settings"], snapshot)
    apply_resolved_provider(manifest, model, source_manifest)
    manifest["config_sha256"] = checkpoint_identity(manifest)
    states = prepare_group_states(root, records, selected, rounds, manifest, revision_pack=pack)
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "input_snapshot.json", snapshot)
    publish_groups(root, states, manifest)
    return root, manifest, states


def run_mixed_reflections(root, manifest, groups, client, api_key, progress):
    """Mixed runs execute the reflection groups serially after the evidence groups."""
    log = CheckpointLog(root)
    failures = FailedResponses(root, manifest)

    def compact(*, interrupted):
        # On success the mixed runner first computes the combined final status.
        if interrupted and log.writes:
            publish_groups(root, groups, manifest)

    with log.compact_on_exit(compact):
        for group, states in groups.items():
            for state in states.values():
                while (prompt := state.next_prompt()) is not None:
                    if progress:
                        progress(f"{group} idx={prompt['idx']} round={prompt['round']} {prompt['stage']}")
                    result = run_reflection_step(client, prompt, manifest["settings"]["generation"],
                                                 secrets=[api_key])
                    failures.record(group, prompt, result, round=prompt["round"])
                    commit_stage(log, manifest, group, state, prompt, result)
                    if result["status"] != "complete":
                        break


def run(args, *, project_root, credentials, client_factory=None, progress=None, preview=False,
        saved_manifest=None):
    root, manifest, states = prepare(args, project_root, preview, saved_manifest)
    if preview:
        return {"preview_root": str(root), "status": "preview", **revision_preview(manifest, states)}
    failed = execute_reflections(
        root, manifest, states, workers=args.workers if args.workers is not None else 1,
        credentials=credentials if credentials is not None else require_credentials,
        client_factory=client_factory, run_step=run_reflection_step,
        progress=progress,
    )
    return {"run_root": str(root), "status": manifest["status"], "has_errors": failed}

