"""Continue saved Helpfulness conversations with complete three-stage reflection rounds."""

from pathlib import Path

from common.skill_spans import PARSER_VERSION
from common.run_contract import (
    RUN_SCHEMA, STAGES, check_published_prompt, check_snapshot, check_template, checkpoint_identity,
    prompt_hashes, published_result, read_baseline, require_run,
)
from common.io_utils import atomic_write_json, load_json, require, required_jsonl, resolve_project_path
from common.qwen_runtime import (
    apply_resolved_provider, check_resume_request, inherited_request, require_credentials, require_resume_provider, validate_settings,
)
from common.reflection_checkpoints import publish_groups
from common.reflection_executor import execute_reflections
from helpfulness_interaction.reflection import (
    GROUP, template_material, ReflectionState, freeze_prompts,
    load_states, run_reflection_step,
)
from common.reflection_render import empty_usage
from common.reflection_state import validate_reflection_metadata


def source_records(source, limit, rounds, manifest):
    predictions = published_result(source, manifest, "predictions.jsonl")
    statuses = published_result(source, manifest, "statuses.jsonl")
    selected = sorted(predictions)[:limit]
    require(bool(selected), "Empty Helpfulness source")
    require(all(idx in statuses for idx in selected), "Missing Helpfulness source statuses")
    needs_history = rounds > 0 and any(statuses[idx]["status"] == "complete" for idx in selected)
    # Zero rounds and skipped queries need no saved conversations or examples.
    prompts = required_jsonl(source, "prompts.jsonl") if needs_history else {}
    process = published_result(source, manifest, "process.jsonl") if needs_history else {}
    records = []
    for idx in selected:
        query = predictions[idx]
        sentence = query["sentence"]
        require(isinstance(sentence, str) and sentence.strip(), f"Missing target sentence idx={idx}")
        eligible = statuses[idx]["status"] == "complete"
        history, examples = [], []
        if eligible and rounds:
            require(idx in prompts and idx in process, f"Missing original conversation idx={idx}")
            check_published_prompt(manifest, idx, prompts[idx]["prompts"])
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
        validate_settings(settings)
        require(settings["variant"] == "self_reflection" and settings["scope"] == "all",
                "Invalid Helpfulness reflection settings")
        check_resume_request(args, settings, "scope", "reflection_rounds")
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
    model, generation = inherited_request(inherited, args)
    validate_settings({"model": model, "generation": generation})
    rounds = 1 if args.reflection_rounds is None else args.reflection_rounds
    require(type(rounds) is int and rounds >= 0, "--reflection-rounds must be nonnegative")
    records = source_records(source, args.limit, rounds, source_manifest)
    settings = {"variant": "self_reflection", "scope": "all", "limit": args.limit,
                "reflection_rounds": rounds, "model": model, "generation": generation}
    manifest = {
        "branch": "helpfulness", "mode": "self_reflection", "run_id": args.run_id,
        "schema_version": RUN_SCHEMA, "parser_version": PARSER_VERSION, **prompt_hashes(template_material(records, rounds), records),
        "settings": settings, "sources": {"helpfulness": {"path": str(source)}},
        "status": "preview" if preview else "prepared",
        "usage_all_attempts": empty_usage(), "usage_requests": [],
    }
    states = {r["idx"]: ReflectionState(r, rounds) for r in records}
    apply_resolved_provider(manifest, model, source_manifest)
    manifest["config_sha256"] = checkpoint_identity(manifest)
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "input_snapshot.json", {"records": records})
    publish_groups(root, {GROUP: states}, manifest)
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
