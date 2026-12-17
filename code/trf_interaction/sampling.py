"""Prepare, resume and reaggregate independent samples for either inference branch."""

from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import Callable

from common import sampling_lifecycle as lifecycle
from common.io_utils import atomic_write_json, load_json, require, resolve_project_path, validate_run_id
from common.qwen_runtime import (
    apply_resolved_provider, check_resume_request, inherited_request, require_resume_provider, validate_settings,
)
from common.run_contract import (
    RUN_SCHEMA, check_snapshot, check_template, checkpoint_identity, prompt_hashes,
    read_baseline, require_run,
)
from common.skill_spans import PARSER_VERSION
from trf_interaction.voting import (
    DEFAULT_IOU_THRESHOLD, VOTING_VERSION, voting_configuration, validated_prediction,
)


@dataclass(frozen=True)
class SamplingBranch:
    name: str
    label: str
    template_material: Callable
    source_inputs: Callable
    validate_records: Callable
    run_conversation: Callable
    require_credentials: Callable
    vote_samples: Callable


def _validate_settings(settings):
    require(settings["variant"] == "multi_sample" and settings["scope"] == "all",
            "Unsupported sampling mode")
    require(type(settings["samples"]) is int and settings["samples"] > 0,
            "--samples must be positive")
    require(settings["limit"] is None or type(settings["limit"]) is int
            and settings["limit"] > 0, "--limit must be positive")
    validate_settings(settings)
    require(settings.get("voting") == voting_configuration(
        settings["samples"], settings.get("iou_threshold")
    ), "Unsupported or changed voting configuration")


def _load_run(root, branch, saved_manifest=None, *, offline=False):
    manifest = saved_manifest if saved_manifest is not None else load_json(root / "manifest.json")
    require_run(manifest, "multi_sample", branch.name)
    _validate_settings(manifest["settings"])
    records = load_json(root / "input_snapshot.json")["records"]
    check_snapshot(manifest, records)
    records = branch.validate_records(records)
    if not offline:
        check_template(manifest, branch.template_material(records))
    states = lifecycle.load_checkpoints(
        root, records, manifest, validated_prediction=validated_prediction,
    )
    return manifest, records, states


def _new_manifest(branch, run_id, settings, source, records, provider, preview=False,
                  *, original=None, reaggregation_source=None):
    manifest = {
        "schema_version": RUN_SCHEMA, "branch": branch.name, "mode": "multi_sample",
        "voting_version": VOTING_VERSION,
        "parser_version": PARSER_VERSION, "run_id": run_id, "settings": settings,
        "sources": {branch.name: {"path": str(source)}},
        "status": "preview" if preview else "prepared",
        **(prompt_hashes(branch.template_material(records), records) if original is None else
           {key: original[key] for key in ("template_sha256", "prompts_sha256")}),
    }
    if original is not None:
        manifest.update(offline_reaggregation=True, reaggregation_source=str(reaggregation_source))
    apply_resolved_provider(manifest, provider)
    manifest["config_sha256"] = checkpoint_identity(manifest)
    return manifest


def _prepare(branch, root, args, project_root, preview, saved_manifest):
    requested = getattr(args, f"{branch.name}_run")
    require(args.variant in (None, "multi_sample") and args.scope in (None, "all"),
            "Multi-sample supports scope=all only")
    require(args.reflection_rounds is None, "Multi-sample rejects reflection options")
    if branch.name == "trf":
        require(not args.helpfulness_run, "Multi-sample mode rejects Helpfulness options")
    if args.resume:
        require(not preview, "Offline preview does not accept --resume")
        manifest, records, states = _load_run(root, branch, saved_manifest)
        require(manifest["run_id"] == args.run_id, "Run ID differs")
        require(not manifest.get("offline_reaggregation"), "Offline reaggregation cannot resume sampling")
        settings = manifest["settings"]
        check_resume_request(args, settings, "samples", "iou_threshold", "temperature")
        source = Path(manifest["sources"][branch.name]["path"])
        require(requested is None or resolve_project_path(project_root, requested).resolve() == source,
                "Resume source path conflicts")
        if (source / "manifest.json").is_file():
            require_resume_provider(manifest, read_baseline(source, branch.name))
        return manifest, records, states

    require(requested is not None, f"New runs require --{branch.name}-run")
    source = resolve_project_path(project_root, requested).resolve()
    source_manifest = read_baseline(source, branch.name)
    inherited = source_manifest["settings"]
    model, generation = inherited_request(inherited, args, default_temperature=0.7)
    count = 5 if args.samples is None else args.samples
    iou_threshold = DEFAULT_IOU_THRESHOLD if args.iou_threshold is None else args.iou_threshold
    settings = {
        "variant": "multi_sample", "scope": "all", "limit": args.limit, "samples": count,
        "model": model, "generation": generation, "iou_threshold": iou_threshold,
        "voting": voting_configuration(count, iou_threshold),
    }
    _validate_settings(settings)
    records = branch.source_inputs(source, args.limit, source_manifest)
    states = lifecycle.empty_checkpoints(records, count)
    manifest = _new_manifest(branch, args.run_id, settings, source, records,
                             source_manifest["provider"]["resolved"], preview)
    root.mkdir(parents=True, exist_ok=False)
    try:
        atomic_write_json(root / "input_snapshot.json", {"records": records})
        lifecycle.save_checkpoints(root, states, manifest)
        if not preview:
            atomic_write_json(root / "manifest.json", manifest)
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return manifest, records, states


def run(branch, args, *, project_root, client_factory=None, progress=None, preview=False,
        saved_manifest=None):
    validate_run_id(args.run_id)
    base = project_root / "output" / f"{branch.name}_interaction"
    root = (base / ".previews" if preview else base) / args.run_id
    if not args.resume and root.exists():
        raise FileExistsError(f"Run ID already exists: {root}. Use --resume or a new run-id.")
    if args.reaggregate_from:
        require(not preview and not args.resume, "Reaggregation does not accept preview or resume")
        source = resolve_project_path(project_root, args.reaggregate_from).resolve()
        old, records, states = _load_run(source, branch, offline=True)
        require(all(row["status"] != "pending" for rows in states.values() for row in rows),
                "Reaggregation requires all sample slots to have been attempted")
        manifest = _new_manifest(branch, args.run_id, old["settings"], old["sources"][branch.name]["path"],
                                 records, old["provider"]["resolved"], original=old, reaggregation_source=source)
        return lifecycle.write_reaggregated_run(branch, root, manifest, records, states, progress=progress)

    manifest, records, states = _prepare(branch, root, args, project_root, preview, saved_manifest)
    return lifecycle.execute_sampling(
        branch, root, manifest, records, states, preview=preview, client_factory=client_factory,
        progress=progress, workers=args.workers if args.workers is not None else 1,
    )
