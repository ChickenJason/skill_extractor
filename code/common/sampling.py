"""Prepare, resume and reaggregate independent samples for either inference branch."""

from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Callable

from common import sampling_lifecycle as lifecycle
from common.consensus import check_consensus, frozen_consensus
from common.consensus.config import consensus_scope
from common.io_utils import (
    atomic_write_json, load_json, require, resolve_project_path, sha256_file, sha256_json, validate_run_id,
)
from common.provenance import check_upstream
from common.qwen_runtime import (
    apply_resolved_provider, check_resume_request, inherited_request, require_resume_provider, validate_settings,
)
from common.run_contract import (
    check_fields, check_interaction_inputs, checkpoint_identity, interaction_input_digest,
    published_result, read_baseline, require_run, valid_digest,
)


@dataclass(frozen=True)
class SamplingBranch:
    name: str
    label: str
    source_inputs: Callable
    validate_records: Callable
    run_conversation: Callable
    require_credentials: Callable


def _validate_settings(settings):
    require(settings["variant"] == "multi_sample" and settings["scope"] == "all",
            "Unsupported sampling mode")
    require(type(settings["samples"]) is int and settings["samples"] > 0,
            "--samples must be positive")
    require(settings["limit"] is None or type(settings["limit"]) is int
            and settings["limit"] > 0, "--limit must be positive")
    validate_settings(settings)


@consensus_scope()
def check_settings(settings, branch):
    fields = {
        "variant", "scope", "limit", "samples", "stage1_max_tokens", "model", "generation",
        "upstream", "baseline_run_id", "baseline_sha256", "source_count", "selected_count",
        "selected_indexes_sha256",
    }
    check_fields(settings, fields | {"aggregation", "aggregation_sha256"}, "sampling settings")
    _validate_settings(settings)
    check_consensus(settings, allowed_fields=fields)
    check_upstream(settings, branch)
    _check_selection(settings)


def _check_selection(settings):
    require(type(settings.get("source_count")) is int and type(settings.get("selected_count")) is int
            and settings["source_count"] >= settings["selected_count"] >= 0
            and settings["selected_count"] == min(settings["source_count"],
                                                  settings["limit"] or settings["source_count"])
            and valid_digest(settings.get("selected_indexes_sha256"))
            and valid_digest(settings.get("baseline_sha256")) and settings.get("baseline_run_id"),
            "Invalid selected sampling input identity")


def _baseline_identity(manifest):
    return sha256_json([manifest["config_sha256"], manifest.get("results_sha256")])


@contextmanager
def source_guard(root):
    """Coordinate online and offline readers without creating or updating source files."""
    with (root / "input_snapshot.json").open("rb") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                # A byte beyond EOF keeps normal snapshot reads independent of the lock.
                stream.seek(1 << 40)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Sampling source is active or cannot be locked") from exc
        yield


def source_files(root):
    names = ("manifest.json", "input_snapshot.json", f"{lifecycle.GROUP}/checkpoints.jsonl",
             lifecycle.UPDATES, *(f"{lifecycle.GROUP}/{n}" for n in lifecycle.OUTPUTS))
    return {name: sha256_file(root/name) for name in names if (root/name).is_file()}


def _load_run(root, branch, *, resume=False):
    # Dispatch reads the mode before acquiring the lock. Recheck the current manifest under lock.
    manifest = load_json(root / "manifest.json")
    require_run(manifest, "multi_sample", branch.name)
    snapshot = load_json(root / "input_snapshot.json")
    check_fields(snapshot, {"records"}, "sampling snapshot")
    records = snapshot["records"]
    check_interaction_inputs(manifest, records)
    records = branch.validate_records(records)
    require(sha256_json([r["idx"] for r in records]) == manifest["settings"]["selected_indexes_sha256"]
            and len(records) == manifest["settings"]["selected_count"], "Selected sampling inputs differ")
    states = lifecycle.load_checkpoints(root, records, manifest)
    verified = None
    if manifest["status"] in ("completed", "completed_with_errors"):
        computed = {r["idx"]: lifecycle.project(r, states[r["idx"]], manifest) for r in records}
        expected = lifecycle.summary(computed, states, manifest, records)
        require(sha256_json(expected) == sha256_json(manifest.get("summary")) and
                (manifest["status"] == "completed") == (not expected["sentences_with_errors"]),
                "Published sampling summary differs")
        missing = []
        digests = lifecycle.output_digests(lifecycle.output_files(computed))
        for relative, digest in digests.items():
            require(manifest.get("results_sha256", {}).get(relative) == digest,
                    "Published sample projections differ")
            if not resume or (root / relative).exists():
                published_result(root, manifest, relative)
            else:
                missing.append(relative)
        verified = lifecycle.VerifiedResults(computed, expected, digests, tuple(missing))
    else:
        require(manifest["status"] in ("prepared", "running"), "Incompatible sampling status")
    return manifest, records, states, verified


def _new_manifest(branch, run_id, settings, source, records, provider, preview=False,
                  *, reaggregation_source=None):
    manifest = {
        "branch": branch.name, "mode": "multi_sample", "run_kind": "online",
        "run_id": run_id, "settings": settings,
        "sources": {branch.name: {"path": str(source)}},
        "status": "preview" if preview else "prepared",
        "input_sha256": interaction_input_digest(records),
    }
    if reaggregation_source is not None:
        manifest.update(run_kind="offline_reaggregation", reaggregation_source=reaggregation_source)
    apply_resolved_provider(manifest, provider)
    manifest["config_sha256"] = checkpoint_identity(manifest)
    manifest["round"] = {"id": 0, "targets": []}
    manifest["round_sha256"] = sha256_json([manifest["config_sha256"], manifest["round"]])
    return manifest


def _prepare(branch, root, args, project_root, preview):
    requested = getattr(args, f"{branch.name}_run")
    require(args.variant in (None, "multi_sample") and args.scope in (None, "all"),
            "Multi-sample supports scope=all only")
    require(args.reflection_rounds is None, "Multi-sample rejects reflection options")
    if branch.name == "trf":
        require(not args.helpfulness_run, "Multi-sample mode rejects Helpfulness options")
    if args.resume:
        require(not preview, "Offline preview does not accept --resume")
        manifest, records, states, verified = _load_run(root, branch, resume=True)
        require(manifest["run_id"] == args.run_id, "Run ID differs")
        require(manifest["run_kind"] == "online", "Offline reaggregation cannot resume sampling")
        settings = manifest["settings"]
        check_resume_request(args, settings, "samples", "temperature")
        source = Path(manifest["sources"][branch.name]["path"])
        require(requested is None or resolve_project_path(project_root, requested).resolve() == source,
                "Resume source path conflicts")
        if (source / "manifest.json").is_file():
            parent = read_baseline(source, branch.name)
            require_resume_provider(manifest, parent)
            require(_baseline_identity(parent) == settings["baseline_sha256"], "Baseline changed")
        return manifest, records, states, verified

    require(requested is not None, f"New runs require --{branch.name}-run")
    source = resolve_project_path(project_root, requested).resolve()
    source_manifest = read_baseline(source, branch.name)
    inherited = source_manifest["settings"]
    model, generation = inherited_request(inherited, args, default_temperature=0.7)
    count = 5 if args.samples is None else args.samples
    settings = {
        "variant": "multi_sample", "scope": "all", "limit": args.limit, "samples": count,
        "stage1_max_tokens": inherited["stage1_max_tokens"],
        "model": model, "generation": generation, **frozen_consensus(),
        "upstream": inherited["upstream"],
        "baseline_run_id": source_manifest["run_id"], "baseline_sha256": _baseline_identity(source_manifest),
    }
    _validate_settings(settings)
    all_records = branch.source_inputs(source, None, source_manifest)
    records = all_records[:args.limit]
    settings.update(source_count=len(all_records), selected_count=len(records),
                    selected_indexes_sha256=sha256_json([r["idx"] for r in records]))
    _check_selection(settings)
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
    return manifest, records, states, None


@consensus_scope()
def run(branch, args, *, project_root, client_factory=None, progress=None, preview=False):
    validate_run_id(args.run_id)
    base = project_root / "output" / f"{branch.name}_interaction"
    root = (base / ".previews" if preview else base) / args.run_id
    if not args.resume and root.exists():
        raise FileExistsError(f"Run ID already exists: {root}. Use --resume or a new run-id.")
    if args.reaggregate_from:
        require(not preview and not args.resume, "Reaggregation does not accept preview or resume")
        source = resolve_project_path(project_root, args.reaggregate_from).resolve()
        with source_guard(source):
            before = source_files(source)
            old, records, states, verified = _load_run(source, branch)
            require(old["run_id"] != args.run_id, "Reaggregation requires a new run-id")
            interrupted = old["status"] == "running"
            require(old["status"] in ("completed", "completed_with_errors") or
                    (interrupted and old["run_kind"] == "online"),
                    "Reaggregation requires all slots attempted in a published or interrupted sampling source")
            if interrupted:
                lifecycle.verify_round(old, states, finished=True)
            evidence = dict(path=str(source), run_id=old["run_id"], source_status=old["status"],
                            recovered_interruption=interrupted, files=before,
                            config_sha256=old["config_sha256"])
            manifest = _new_manifest(branch, args.run_id, old["settings"], old["sources"][branch.name]["path"],
                                     records, old["provider"]["resolved"], reaggregation_source=evidence)
            manifest["round"] = old["round"]
            manifest["round_sha256"] = sha256_json([manifest["config_sha256"], old["round"]])
            def verify_source():
                require(before == source_files(source), "Sampling source changed during reaggregation")
            verify_source()
            return lifecycle.write_reaggregated_run(root, manifest, records, states, verified=verified,
                                                    progress=progress, verify_source=verify_source)

    def execute(prepared):
        manifest, records, states, verified = prepared
        return lifecycle.execute_sampling(
            branch, root, manifest, records, states, verified=verified, preview=preview,
            client_factory=client_factory, progress=progress, workers=args.workers if args.workers is not None else 1,
        )

    if args.resume:
        with source_guard(root):
            return execute(_prepare(branch, root, args, project_root, preview))
    prepared = _prepare(branch, root, args, project_root, preview)
    with source_guard(root):
        return execute(prepared)
