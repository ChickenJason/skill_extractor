"""Standalone TRF reflection inputs and the serial reflection loop for mixed runs."""

from copy import deepcopy
from pathlib import Path

from common.run_contract import RUN_SCHEMA, check_snapshot, check_template, prompt_hashes, read_baseline
from common.io_utils import atomic_write_json, load_json, resolve_project_path
from common.qwen_runtime import apply_resolved_provider, require_credentials, require_resume_provider
from common.reflection_executor import execute_reflections
from common.checkpoint_log import CheckpointLog
from common.reflection_checkpoints import commit_stage, publish_groups
from common.reflection_render import empty_usage
from trf_interaction.core import STAGES, groups, schedule, span_keys
from trf_interaction.reflection import (
    CHECKPOINT_VERSION, template_material, freeze_prompts, prepare_group_states,
    run_reflection_step, validate_reflection_manifest,
)
from trf_interaction.sources import indexed, required_jsonl, require, validate_generation


def _source_records(trf_root, peer_root, limit, rounds, scope="all"):
    predictions = required_jsonl(trf_root, "predictions.jsonl")
    statuses = required_jsonl(trf_root, "statuses.jsonl")
    require(bool(predictions), "Empty TRF source")
    selected = groups("self_reflection", scope)
    peer_predictions = required_jsonl(peer_root, "predictions.jsonl") if peer_root else {}
    peer_statuses = required_jsonl(peer_root, "statuses.jsonl") if peer_root else {}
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
        process = required_jsonl(trf_root, "process.jsonl")
        prompts = indexed(load_json(trf_root / "prompts/records.json"), "TRF prompts")
        for record in active:
            idx = record["idx"]
            require(idx in prompts and idx in process, f"Missing original TRF conversation idx={idx}")
            require(prompts[idx]["sentence"] == record["sentence"], f"TRF prompt sentence differs idx={idx}")
            for stage in STAGES:
                user = prompts[idx]["prompts"][stage]
                answer = process[idx]["responses"][stage]["content"]
                require(isinstance(user, str) and user and isinstance(answer, str),
                        f"Missing original TRF conversation idx={idx} {stage}")
                record["trf_history"].extend([{"role": "user", "content": user},
                                              {"role": "assistant", "content": answer}])
            record["trf"]["demonstrations"] = [
                {"sentence": demo["sentence"], "trfs": [{"word": t["word"]} for t in demo["trfs"]]}
                for demo in process[idx]["retrieval"]["demonstrations"]
            ]
    freeze_prompts(records, rounds, selected)
    return records


def prepare(args, project_root, preview):
    base = project_root / "output/trf_interaction"
    root = (base / ".previews" if preview else base) / args.run_id
    def path(value):
        return resolve_project_path(project_root, value).resolve()
    if args.resume:
        require(not preview, "Offline preview does not accept --resume")
        manifest = load_json(root / "manifest.json")
        validate_reflection_manifest(manifest, mixed=False)
        require(manifest["run_id"] == args.run_id, "Run ID differs")
        settings = manifest["settings"]
        require(settings["variant"] == "self_reflection", "Not a standalone reflection run")
        require(manifest["groups"] == groups("self_reflection", settings["scope"]), "Resume group list differs")
        for name in ("variant", "scope", "limit", "reflection_rounds"):
            require(getattr(args, name) is None or getattr(args, name) == settings[name], f"Resume {name} conflicts")
        for name, saved in (("model", settings["model"]["name"]), ("max_tokens", settings["generation"]["max_tokens"])):
            require(getattr(args, name) is None or getattr(args, name) == saved, f"Resume {name} conflicts")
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
        records = load_json(root / "input_snapshot.json")["records"]
        check_snapshot(manifest, records)
        check_template(manifest, template_material(records, settings["reflection_rounds"]))
        states = prepare_group_states(root, records, manifest["groups"], settings["reflection_rounds"],
                                      resume_manifest=manifest)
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
    if peer_root:
        read_baseline(peer_root, "helpfulness")
    inherited = source_manifest["compatibility"]
    model, generation = deepcopy(inherited["model"]), deepcopy(inherited["generation"])
    if args.model is not None:
        model["name"] = args.model
    if args.max_tokens is not None:
        generation["max_tokens"] = args.max_tokens
    validate_generation(model, generation)
    records = _source_records(trf_root, peer_root, args.limit, rounds, scope)
    manifest = {"mode": "self_reflection", "reflection_version": CHECKPOINT_VERSION, "run_id": args.run_id,
                "schema_version": RUN_SCHEMA, "branch": "trf",
                **prompt_hashes(template_material(records, rounds), records),
                "status": "preview" if preview else "prepared", "groups": selected,
                "settings": {"variant": "self_reflection", "scope": scope, "limit": args.limit,
                             "reflection_rounds": rounds, "model": model, "generation": generation},
                "sources": {"trf": {"path": str(trf_root)}},
                "usage_all_attempts": empty_usage(), "usage_requests": []}
    if peer_root:
        manifest["sources"]["helpfulness"] = {"path": str(peer_root)}
    apply_resolved_provider(manifest, model, source_manifest)
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "input_snapshot.json", {"records": records})
    states = prepare_group_states(root, records, selected, rounds)
    atomic_write_json(root / "manifest.json", manifest)
    return root, manifest, states


def run_mixed_reflections(root, manifest, groups, client, api_key, progress):
    """Mixed runs execute the reflection groups serially after the evidence groups."""
    log = CheckpointLog(root)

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
                    commit_stage(log, manifest, group, state, prompt, result)
                    if result["status"] != "complete":
                        break


def run(args, *, project_root, credentials, client_factory=None, progress=None, preview=False):
    root, manifest, states = prepare(args, project_root, preview)
    if preview:
        return {"preview_root": str(root), "status": "preview"}
    failed = execute_reflections(
        root, manifest, states, workers=args.workers if args.workers is not None else 1,
        credentials=credentials if credentials is not None else require_credentials,
        client_factory=client_factory, run_step=run_reflection_step,
        progress=progress,
    )
    return {"run_root": str(root), "status": manifest["status"], "has_errors": failed}

