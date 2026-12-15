"""Continue saved Helpfulness conversations with complete three-stage reflection rounds."""

from copy import deepcopy
from pathlib import Path

from common.run_contract import RUN_SCHEMA, check_snapshot, check_template, prompt_hashes, read_baseline, require_run
from common.io_utils import atomic_write_json, load_json, resolve_project_path
from common.qwen_runtime import apply_resolved_provider, require_credentials, require_resume_provider
from common.reflection_checkpoints import publish_groups
from common.reflection_executor import execute_reflections
from helpfulness_interaction.reflection import (
    GROUP, STAGES, template_material, ReflectionState, freeze_prompts,
    load_states, run_reflection_step,
)
from common.reflection_render import empty_usage
from common.reflection_state import validate_reflection_metadata
from trf_interaction.sources import require, required_jsonl, validate_generation


def source_records(source, limit, rounds):
    predictions = required_jsonl(source, "predictions.jsonl")
    statuses = required_jsonl(source, "statuses.jsonl")
    selected = sorted(predictions)[:limit]
    require(bool(selected), "Empty Helpfulness source")
    require(all(idx in statuses for idx in selected), "Missing Helpfulness source statuses")
    needs_history = rounds > 0 and any(statuses[idx]["status"] == "complete" for idx in selected)
    # Zero rounds and skipped queries need no saved conversations or examples.
    prompts = required_jsonl(source, "prompts.jsonl") if needs_history else {}
    process = required_jsonl(source, "process.jsonl") if needs_history else {}
    records = []
    for idx in selected:
        query = predictions[idx]
        sentence = query["sentence"]
        require(isinstance(sentence, str) and sentence.strip(), f"Missing target sentence idx={idx}")
        eligible = statuses[idx]["status"] == "complete"
        history, examples = [], []
        if eligible and rounds:
            require(idx in prompts and idx in process, f"Missing original conversation idx={idx}")
            for stage in STAGES:
                user = prompts[idx]["prompts"][stage]
                answer = process[idx]["responses"][stage]["content"]
                require(isinstance(user, str) and user and isinstance(answer, str),
                        f"Missing original Helpfulness conversation idx={idx} {stage}")
                history.extend([{"role": "user", "content": user},
                                {"role": "assistant", "content": answer}])
            for number, demo in enumerate(process[idx]["retrieval"]["demonstrations"], 1):
                text = demo["sentence"]
                skills = [span["text"] for span in demo["pseudo_annotation"]["spans"]]
                require(isinstance(text, str) and text.strip()
                        and all(isinstance(term, str) and term.strip() for term in skills),
                        f"Missing example sentence or skill text idx={idx} example={number}")
                examples.append({"example_id": number, "sentence": text, "skills": skills})
        record = {"idx": idx, "sentence": sentence, "eligible": eligible,
                  "baseline_prediction": query["prediction"], "history": history, "examples": examples}
        freeze_prompts(record, rounds)
        records.append(record)
    return records


def prepare(args, project_root, preview, saved_manifest=None):
    base = project_root / "output/helpfulness_interaction"
    root = (base / ".previews" if preview else base) / args.run_id
    if args.resume:
        manifest = saved_manifest if saved_manifest is not None else load_json(root / "manifest.json")
        require_run(manifest, "self_reflection", "helpfulness")
        require(manifest["run_id"] == args.run_id, "Run ID differs")
        validate_reflection_metadata(manifest)
        settings = manifest["settings"]
        require(settings["variant"] == "self_reflection" and settings["scope"] == "all",
                "Invalid Helpfulness reflection settings")
        for key in ("scope", "limit", "reflection_rounds"):
            require(getattr(args, key) is None or getattr(args, key) == settings[key],
                    f"Resume {key} conflicts")
        for key, saved in (("model", settings["model"]["name"]),
                           ("max_tokens", settings["generation"]["max_tokens"])):
            require(getattr(args, key) is None or getattr(args, key) == saved,
                    f"Resume {key} conflicts")
        require(args.helpfulness_run is None or str(resolve_project_path(
            project_root, args.helpfulness_run
        ).resolve()) == manifest["sources"]["helpfulness"]["path"], "Resume source path conflicts")
        source_manifest = Path(manifest["sources"]["helpfulness"]["path"]) / "manifest.json"
        if source_manifest.is_file():
            require_resume_provider(
                manifest, settings["model"], read_baseline(source_manifest.parent, "helpfulness"),
            )
        records = load_json(root / "input_snapshot.json")["records"]
        check_snapshot(manifest, records)
        check_template(manifest, template_material(records, settings["reflection_rounds"]))
        states = load_states(root, records, settings["reflection_rounds"], manifest)
        publish_groups(root, {GROUP: states}, manifest, recovering=True)
        return root, manifest, states
    if root.exists():
        raise FileExistsError(f"Run ID already exists: {root}. Use --resume or a new run-id.")
    require(args.helpfulness_run is not None, "New runs require --helpfulness-run")
    source = resolve_project_path(project_root, args.helpfulness_run).resolve()
    source_manifest = read_baseline(source, "helpfulness")
    inherited = source_manifest["compatibility"]
    model, generation = deepcopy(inherited["model"]), deepcopy(inherited["generation"])
    if args.model is not None:
        model["name"] = args.model
    if args.max_tokens is not None:
        generation["max_tokens"] = args.max_tokens
    validate_generation(model, generation)
    rounds = 1 if args.reflection_rounds is None else args.reflection_rounds
    require(type(rounds) is int and rounds >= 0, "--reflection-rounds must be nonnegative")
    records = source_records(source, args.limit, rounds)
    settings = {"variant": "self_reflection", "scope": "all", "limit": args.limit,
                "reflection_rounds": rounds, "model": model, "generation": generation}
    manifest = {
        "branch": "helpfulness", "mode": "self_reflection", "run_id": args.run_id,
        "schema_version": RUN_SCHEMA, **prompt_hashes(template_material(records, rounds), records),
        "settings": settings, "sources": {"helpfulness": {"path": str(source)}},
        "status": "preview" if preview else "prepared",
        "usage_all_attempts": empty_usage(), "usage_requests": [],
    }
    states = {r["idx"]: ReflectionState(r, rounds) for r in records}
    apply_resolved_provider(manifest, model, source_manifest)
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "input_snapshot.json", {"records": records})
    publish_groups(root, {GROUP: states})
    atomic_write_json(root / "manifest.json", manifest)
    return root, manifest, states


def run(args, *, project_root, client_factory=None, progress=None, preview=False, saved_manifest=None):
    root, manifest, states = prepare(args, project_root, preview, saved_manifest)
    if preview:
        return {"preview_root": str(root), "status": "preview"}
    if progress:
        progress(f"Helpfulness reflection: queries={len(states)}, "
                 f"rounds={manifest['settings']['reflection_rounds']}; output={root}")
    failed = execute_reflections(
        root, manifest, {GROUP: states}, workers=args.workers if args.workers is not None else 1,
        credentials=require_credentials, client_factory=client_factory, run_step=run_reflection_step,
        progress=progress,
    )
    if progress:
        progress(f"Helpfulness reflection finished: {manifest['status']}; output={root}")
    return {"run_root": str(root), "status": manifest["status"], "has_errors": failed}
