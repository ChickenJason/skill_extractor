"""Reparse and reaggregate a completed five-sample run without network access."""

from __future__ import annotations

import argparse
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from self_annotator.config import load_annotation_run, load_config  # noqa: E402
from common.consensus.config import consensus_scope  # noqa: E402
from common.run_contract import checkpoint_identity  # noqa: E402
from common.io_utils import (  # noqa: E402
    atomic_write_json,
    atomic_write_jsonl,
    build_self_annotation_run_paths,
    jsonl_sha256,
    load_json,
    read_jsonl,
    require,
    resolve_project_path,
    sha256_file,
    utc_now,
)
from self_annotator.ask_qwen import validate_config  # noqa: E402
from self_annotator.parse_answers import parse_raw_records  # noqa: E402
from self_annotator.validator import (  # noqa: E402
    _check_evidence, _validate_artifacts, _validate_projections,
)
from self_annotator.records import (  # noqa: E402
    ARTIFACTS, AttemptLog, check_artifact, check_reference, frozen_records, published_hashes, verify_publication,
)
from self_annotator.selection import (  # noqa: E402
    select_annotations,
    write_selection_outputs,
)
from self_annotator.consensus import (  # noqa: E402
    aggregate_records,
    write_aggregation_outputs,
)


def _validate_source(source_root: Path) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    manifest_path = source_root / "manifest.json"
    raw_path = source_root / "raw" / "responses.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Source manifest is missing: {manifest_path}")
    if not raw_path.is_file():
        raise FileNotFoundError(f"Source raw responses are missing: {raw_path}")
    source_manifest = load_json(manifest_path)
    verify_publication(source_manifest)
    source_settings = source_manifest["settings"]
    if source_manifest["run_kind"] != "online":
        raise ValueError("Expected an online source")
    latest = AttemptLog(source_root, source_manifest,
                        frozen_records(source_root, source_manifest)).replay().records()
    if len(latest) != source_settings["selected_count"]:
        raise ValueError("Missing raw answers for offline reaggregation")
    records = [latest[idx] for idx in sorted(latest)]
    return raw_path, records, source_manifest


def _write_derived(paths, settings, parsed):
    evidence = aggregate_records(parsed, settings["aggregation"])
    selected = _write_projections(paths, settings, evidence)
    return selected, evidence


def _write_projections(paths, settings, evidence):
    consensus, audit, uncertainty = evidence
    write_aggregation_outputs(paths.aggregated, consensus, audit, uncertainty)
    formal, decisions = select_annotations(consensus)
    write_selection_outputs(
        paths.selected, formal, decisions,
        dataset_id=settings["dataset_id"], source_sha256=settings["input_sha256"],
    )
    return len(formal)


@consensus_scope()
def repair_derived(*, config_path, run_id):
    """Reconstruct missing projections locally. Never replace a differing published file."""
    _, paths, manifest = load_annotation_run(PROJECT_ROOT, config_path, run_id)
    require(manifest["run_kind"] == "offline_reaggregation", "Expected an offline derived run")
    check_reference(paths, manifest)
    parsed_path = paths.parsed / "samples.jsonl"
    check_artifact(parsed_path, manifest["parsed_sha256"])
    missing = []
    for key, name in ARTIFACTS.items():
        if key == "parsed_sha256":
            continue
        if (paths.root / name).exists():
            check_artifact(paths.root / name, manifest[key])
        else:
            missing.append(name)
    report = "selected/summary.json"
    if not (paths.root / report).exists():
        missing.append(report)
    # Independently replay the local parsed file once, even when nothing is missing.
    evidence = _check_evidence(paths, manifest)
    if missing:
        with TemporaryDirectory() as folder:
            temp = build_self_annotation_run_paths(Path(folder), {"runs_root": "."}, run_id)
            _write_projections(temp, manifest["settings"], evidence)
            for key, name in ARTIFACTS.items():
                if key != "parsed_sha256":
                    check_artifact(temp.root / name, manifest[key])
            if report not in missing:
                saved = load_json(paths.root / report)
                fresh = load_json(temp.root / report)
                fresh["updated_at"] = saved.get("updated_at")
                require(saved == fresh, "Selected summary differs")
            for name in missing:
                source, target = temp.root / name, paths.root / name
                require(not target.exists(), f"Target changed while repairing {name}")
                if name.endswith(".jsonl"):
                    atomic_write_jsonl(target, read_jsonl(source))
                else:
                    atomic_write_json(target, load_json(source))
    check_reference(paths, manifest)
    return _validate_projections(paths, manifest)


@consensus_scope()
def reaggregate_run(
    *, source_root: Path, run_id: str, config: dict[str, Any]
) -> dict[str, Any]:
    """Create an immutable derived run from archived raw responses."""

    validate_config(config)
    paths = build_self_annotation_run_paths(PROJECT_ROOT, config["output"], run_id)
    source_root = source_root.resolve()
    before = sha256_file(source_root / "manifest.json")
    raw_path, raw_records, source_manifest = _validate_source(source_root)
    source_manifest_path = source_root / "manifest.json"
    raw_sha_before = sha256_file(raw_path)
    manifest_sha_before = sha256_file(source_manifest_path)

    log_path = source_root / "raw/sample_attempts.jsonl"
    log_before = sha256_file(log_path)
    if (before != manifest_sha_before or log_before != source_manifest["attempts_sha256"]
            or raw_sha_before != source_manifest["raw_sha256"]):
        raise ValueError("Source files changed during validation")
    if paths.root.exists():
        raise FileExistsError(f"Target run directory is not empty: {paths.root}")
    paths.root.mkdir(parents=True, exist_ok=False)
    settings = {
        **{key: value for key, value in source_manifest["settings"].items()
           if key not in ("input_path", "prompt_input_path")},
        "source_attempts_sha256": log_before,
        "source_run_id": source_manifest.get("run_id"),
        "source_raw_path": str(raw_path),
        "source_raw_sha256": raw_sha_before,
        "source_manifest_path": str(source_manifest_path),
        "source_manifest_sha256": manifest_sha_before,
        "network_called": False,
    }
    manifest: dict[str, Any] = {
        "mode": "self_annotation",
        "provider": {"resolved": source_manifest["provider"]["resolved"]},
        "run_id": run_id,
        "run_kind": "offline_reaggregation",
        "status": "running",
        "publication_status": "postprocessing",
        "created_at": utc_now(),
        "network_called": False,
        "settings": settings,
    }
    manifest["config_sha256"] = checkpoint_identity(manifest)
    atomic_write_json(paths.manifest, manifest)
    reference_path = paths.raw / "source_reference.json"
    reference = {
        "source_run_root": str(source_root),
        "source_run_id": source_manifest["run_id"],
        "source_attempts_sha256": log_before,
        "source_raw_path": str(raw_path),
        "source_raw_sha256": raw_sha_before,
        "source_manifest_path": str(source_manifest_path),
        "source_manifest_sha256": manifest_sha_before,
        "source_record_count": len(raw_records),
        "network_called": False,
    }

    try:
        atomic_write_json(reference_path, reference)
        parsed = parse_raw_records(raw_records)
        parsed_path = paths.parsed / "samples.jsonl"
        parsed_digest = jsonl_sha256(parsed)
        atomic_write_jsonl(parsed_path, parsed)
        require(sha256_file(parsed_path) == parsed_digest, "Written samples.jsonl differs from parsed samples")

        selected, evidence = _write_derived(paths, settings, parsed)
        hashes = published_hashes(paths)
        require(hashes["parsed_sha256"] == parsed_digest, "Parsed samples.jsonl changed during reaggregation")
        manifest.update(
            {
                "status": source_manifest["status"],
                "publication_status": "published",
                "completed_at": utc_now(),
                "source_unchanged": True,
                **hashes,
                "summary": {
                    "source_records": len(raw_records),
                    "parsed_samples": len(parsed),
                    "consensus_records": len(evidence[0]),
                    "formal_annotations": selected,
                },
            }
        )
        verify_publication(manifest)
        check_reference(paths, manifest)
        _validate_artifacts(paths, manifest, expected_aggregation=evidence)

        def verify_source():
            require(load_json(reference_path) == reference, "Derived source reference differs from source")
            if (sha256_file(log_path) != log_before or sha256_file(raw_path) != raw_sha_before
                    or sha256_file(source_manifest_path) != manifest_sha_before):
                raise RuntimeError("Source files changed during offline reaggregation")

        verify_source()
        atomic_write_json(paths.manifest, manifest)
        verify_source()
        return manifest
    except Exception as error:
        manifest.update(
            {
                "status": "failed", "publication_status": "postprocessing",
                "failed_at": utc_now(),
                "error": {"type": error.__class__.__name__, "message": str(error)},
            }
        )
        atomic_write_json(paths.manifest, manifest)
        raise


@consensus_scope()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source-run-root", type=Path)
    mode.add_argument("--repair-derived", action="store_true",
                      help="Rebuild missing files from the published derived run's local parsed samples")
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "config" / "self_annotator_qwen.json"
    )
    args = parser.parse_args()

    config_path = resolve_project_path(PROJECT_ROOT, args.config)
    if args.repair_derived:
        print(repair_derived(config_path=config_path, run_id=args.run_id))
        return
    config = load_config(config_path)
    source_root = resolve_project_path(PROJECT_ROOT, args.source_run_root)
    manifest = reaggregate_run(
        source_root=source_root, run_id=args.run_id, config=config
    )
    output_root = resolve_project_path(PROJECT_ROOT, config["output"]["runs_root"]) / manifest["run_id"]
    print(
        f"offline reaggregation completed: {manifest['summary']['consensus_records']} "
        f"sentences -> {output_root}"
    )


if __name__ == "__main__":
    main()
