"""Prepare, resume and reaggregate independent samples for either inference branch."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from common import sampling_lifecycle as lifecycle
from common.io_utils import atomic_write_json, load_json, resolve_project_path, validate_run_id
from common.qwen_runtime import apply_resolved_provider, require_resume_provider
from common.run_contract import RUN_SCHEMA, check_prompts, prompt_hashes, read_baseline, require_run
from common.skill_spans import PARSER_VERSION
from trf_interaction.sources import require, validate_generation
from trf_interaction.voting import (
    DEFAULT_IOU_THRESHOLD, VOTING_VERSION, voting_configuration, validated_prediction,
)


@dataclass(frozen=True)
class SamplingBranch:
    name: str
    label: str
    sampling_version: str
    template_material: Callable
    source_inputs: Callable
    validate_records: Callable
    run_conversation: Callable
    require_credentials: Callable
    vote_samples: Callable


def _validate_settings(settings, version):
    require(settings["variant"] == "multi_sample" and settings["scope"] == "all",
            "Unsupported sampling mode")
    require(type(settings["samples"]) is int and settings["samples"] > 0,
            "--samples must be positive")
    require(settings["limit"] is None or type(settings["limit"]) is int
            and settings["limit"] > 0, "--limit must be positive")
    validate_generation(settings["model"], settings["generation"])
    require(version == VOTING_VERSION, "Unsupported voting version; use a new run-id")
    require(settings.get("voting") == voting_configuration(
        settings["samples"], settings.get("iou_threshold")
    ), "Unsupported or changed voting configuration")


def _load_run(root, branch, saved_manifest=None):
    manifest = saved_manifest if saved_manifest is not None else load_json(root / "manifest.json")
    require_run(manifest, "multi_sample", branch.name)
    require(manifest.get("sampling_version") == branch.sampling_version
            and manifest.get("parser_version") == PARSER_VERSION,
            "Incompatible multi-sample manifest. Use a new run-id.")
    _validate_settings(manifest["settings"], manifest.get("voting_version"))
    records = load_json(root / "input_snapshot.json")["records"]
    check_prompts(manifest, branch.template_material(), records)
    records = branch.validate_records(records)
    states = lifecycle.load_checkpoints(
        root, records, manifest["settings"]["samples"], validated_prediction=validated_prediction,
    )
    return manifest, records, states


def _new_manifest(branch, run_id, settings, source, records, provider, preview=False):
    manifest = {
        "schema_version": RUN_SCHEMA, "branch": branch.name, "mode": "multi_sample",
        "sampling_version": branch.sampling_version, "voting_version": VOTING_VERSION,
        "parser_version": PARSER_VERSION, "run_id": run_id, "settings": settings,
        "sources": {branch.name: {"path": str(source)}},
        "status": "preview" if preview else "prepared",
        **prompt_hashes(branch.template_material(), records),
    }
    apply_resolved_provider(manifest, provider)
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
        for key, saved in (
            ("samples", settings["samples"]), ("limit", settings["limit"]),
            ("iou_threshold", settings["iou_threshold"]), ("model", settings["model"]["name"]),
            ("max_tokens", settings["generation"]["max_tokens"]),
            ("temperature", settings["generation"]["temperature"]),
        ):
            require(getattr(args, key) is None or getattr(args, key) == saved, f"Resume {key} conflicts")
        source = Path(manifest["sources"][branch.name]["path"])
        require(requested is None or resolve_project_path(project_root, requested).resolve() == source,
                "Resume source path conflicts")
        if (source / "manifest.json").is_file():
            require_resume_provider(manifest, read_baseline(source, branch.name))
        return manifest, records, states

    require(requested is not None, f"New runs require --{branch.name}-run")
    source = resolve_project_path(project_root, requested).resolve()
    source_manifest = read_baseline(source, branch.name)
    inherited = source_manifest["compatibility"]
    model, generation = deepcopy(inherited["model"]), deepcopy(inherited["generation"])
    generation["temperature"] = 0.7 if args.temperature is None else args.temperature
    if args.model is not None:
        model["name"] = args.model
    if args.max_tokens is not None:
        generation["max_tokens"] = args.max_tokens
    count = 5 if args.samples is None else args.samples
    iou_threshold = DEFAULT_IOU_THRESHOLD if args.iou_threshold is None else args.iou_threshold
    settings = {
        "variant": "multi_sample", "scope": "all", "limit": args.limit, "samples": count,
        "model": model, "generation": generation, "iou_threshold": iou_threshold,
        "voting": voting_configuration(count, iou_threshold),
    }
    _validate_settings(settings, VOTING_VERSION)
    records = branch.source_inputs(source, args.limit, source_manifest)
    states = lifecycle.empty_checkpoints(records, count)
    manifest = _new_manifest(branch, args.run_id, settings, source, records,
                             source_manifest["provider"]["resolved"], preview)
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "input_snapshot.json", {"records": records})
    lifecycle.save_checkpoints(root, states)
    atomic_write_json(root / "manifest.json", manifest)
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
        old, records, states = _load_run(source, branch)
        require(all(row["status"] != "pending" for rows in states.values() for row in rows),
                "Reaggregation requires all sample slots to have been attempted")
        manifest = _new_manifest(branch, args.run_id, old["settings"], old["sources"][branch.name]["path"],
                                 records, old["provider"]["resolved"])
        manifest.update(offline_reaggregation=True, reaggregation_source=str(source))
        return lifecycle.write_reaggregated_run(branch, root, manifest, records, states, progress=progress)

    manifest, records, states = _prepare(branch, root, args, project_root, preview, saved_manifest)
    return lifecycle.execute_sampling(
        branch, root, manifest, records, states, preview=preview, client_factory=client_factory,
        progress=progress, workers=args.workers if args.workers is not None else 1,
    )
