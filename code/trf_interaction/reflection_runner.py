"""Standalone reflection inputs and execution, without experiment audit outputs."""

from copy import deepcopy
from pathlib import Path

from common.io_utils import atomic_write_json, load_json, resolve_project_path
from common.qwen_runtime import apply_resolved_provider, create_client, require_credentials, require_resume_provider, resolve_provider
from trf_interaction.AskQwen_interaction import run_reflection_step
from trf_interaction.core import PROMPT_VERSION, STAGES, groups, span_keys
from trf_interaction.reflection import (
    ReflectionState, freeze_prompts, load_states, save_states, has_errors,
)
from trf_interaction.sources import indexed, required_jsonl, require, validate_generation


def _source_records(trf_root, peer_root, limit, rounds):
    predictions = required_jsonl(trf_root, "predictions.jsonl")
    statuses = required_jsonl(trf_root, "statuses.jsonl")
    process = required_jsonl(trf_root, "process.jsonl")
    prompts = indexed(load_json(trf_root / "prompts/records.json"), "TRF prompts")
    require(bool(predictions), "Empty TRF source")
    peer_predictions = required_jsonl(peer_root, "predictions.jsonl") if peer_root else {}
    peer_statuses = required_jsonl(peer_root, "statuses.jsonl") if peer_root else {}
    records = []
    for idx in sorted(predictions)[:limit]:
        query = predictions[idx]
        sentence = query["sentence"]
        require(isinstance(sentence, str) and sentence.strip(), "Missing target sentence")
        require(prompts[idx]["sentence"] == sentence, f"TRF prompt sentence differs idx={idx}")
        valid = statuses[idx]["status"] == "complete"
        history = []
        if valid:
            for stage in STAGES:
                user = prompts[idx]["prompts"][stage]
                answer = process[idx]["responses"][stage]["content"]
                require(isinstance(user, str) and user and isinstance(answer, str), "Missing original TRF conversation")
                history.extend([{"role": "user", "content": user}, {"role": "assistant", "content": answer}])
        common_valid, disagrees = False, None
        if peer_root:
            require(peer_predictions[idx]["sentence"] == sentence, f"Peer sentence differs idx={idx}")
            common_valid = valid and peer_statuses[idx]["status"] == "complete"
            if common_valid:
                disagrees = span_keys(query["prediction"]) != span_keys(peer_predictions[idx]["prediction"])
        records.append({"idx": idx, "sentence": sentence, "trf_eligible": valid,
                        "eligible": common_valid, "disagrees": disagrees, "trf_history": history,
                        "trf": {"prediction": query["prediction"],
                                "demonstrations": process[idx]["retrieval"]["demonstrations"] if valid and rounds else []}})
    freeze_prompts(records, rounds)
    for record in records:
        del record["trf"]["demonstrations"]
    return records


def prepare(args, project_root, preview):
    base = project_root / "output/trf_interaction"
    root = (base / ".previews" if preview else base) / args.run_id
    def path(value):
        return resolve_project_path(project_root, value).resolve()
    if args.resume:
        require(not preview, "Offline preview does not accept --resume")
        manifest = load_json(root / "manifest.json")
        snapshot = load_json(root / "input_snapshot.json")
        require(manifest["run_id"] == args.run_id, "Run ID differs")
        require(manifest.get("mode") == "self_reflection" and manifest.get("reflection_version") == 1,
                "Unsupported reflection checkpoint format; use a new run-id")
        require(manifest.get("prompt_version") == PROMPT_VERSION,
                "Unsupported reflection prompt version; use a new run-id")
        settings = manifest["settings"]
        require(settings["variant"] == "self_reflection", "Not a standalone reflection run")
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
                source_manifests.append(load_json(source_manifest))
        if source_manifests:
            require_resume_provider(manifest, settings["model"], *source_manifests)
        records = snapshot["records"]
        return root, manifest, records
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
    inherited = load_json(trf_root / "manifest.json")["compatibility"]
    model, generation = deepcopy(inherited["model"]), deepcopy(inherited["generation"])
    if args.model is not None:
        model["name"] = args.model
    if args.max_tokens is not None:
        generation["max_tokens"] = args.max_tokens
    validate_generation(model, generation)
    records = _source_records(trf_root, peer_root, args.limit, rounds)
    manifest = {"mode": "self_reflection", "reflection_version": 1, "run_id": args.run_id,
                "prompt_version": PROMPT_VERSION,
                "status": "preview" if preview else "prepared", "groups": selected,
                "settings": {"variant": "self_reflection", "scope": scope, "limit": args.limit,
                             "reflection_rounds": rounds, "model": model, "generation": generation},
                "sources": {"trf": {"path": str(trf_root)}}}
    if peer_root:
        manifest["sources"]["helpfulness"] = {"path": str(peer_root)}
    apply_resolved_provider(manifest, model, load_json(trf_root / "manifest.json"))
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "input_snapshot.json", {"records": records})
    for group in selected:
        save_states(root, group, {r["idx"]: ReflectionState(r, group, rounds) for r in records})
    atomic_write_json(root / "manifest.json", manifest)
    return root, manifest, records


def run(args, *, project_root, credentials, client_factory=None, progress=None, preview=False):
    root, manifest, records = prepare(args, project_root, preview)
    settings = manifest["settings"]
    states = {}
    for group in groups("self_reflection", settings["scope"]):
        states[group] = load_states(root, records, group, settings["reflection_rounds"])
        save_states(root, group, states[group])
    if preview:
        return {"preview_root": str(root), "status": "preview"}
    pending = [(g, s) for g, rows in states.items() for s in rows.values() if s.next_prompt() is not None]
    if pending:
        client_model = {**settings["model"], "provider": resolve_provider(settings["model"], manifest)}
        api_key, base_url = credentials(client_model) if credentials is not None else require_credentials(client_model)
        client = create_client(api_key=api_key, base_url=base_url, model=client_model,
                               generation=settings["generation"], client_factory=client_factory)
        manifest["status"] = "running"
        atomic_write_json(root / "manifest.json", manifest)
        for group, state in pending:
            while (prompt := state.next_prompt()) is not None:
                if progress:
                    progress(f"{group} idx={prompt['idx']} round={prompt['round']} {prompt['stage']}")
                result = run_reflection_step(client, prompt, settings["generation"], secrets=[api_key])
                state.accept(result)
                save_states(root, group, states[group])
                if result["status"] != "complete":
                    break
    failed = any(has_errors(rows) for rows in states.values())
    manifest["status"] = "completed_with_errors" if failed else "completed"
    atomic_write_json(root / "manifest.json", manifest)
    return {"run_root": str(root), "status": manifest["status"], "has_errors": failed}

