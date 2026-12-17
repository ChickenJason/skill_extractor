"""Reparse and reaggregate a completed five-sample run without network access."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from self_annotator.config import load_config  # noqa: E402
from common.run_contract import RUN_SCHEMA, checkpoint_identity, require_run  # noqa: E402
from common.io_utils import (  # noqa: E402
    atomic_write_json,
    atomic_write_jsonl,
    build_self_annotation_run_paths,
    load_json,
    resolve_project_path,
    sha256_file,
    utc_now,
)
from self_annotator.ask_qwen import validate_config  # noqa: E402
from self_annotator.parse_answers import (  # noqa: E402
    build_parse_summary,
    parse_raw_records,
)
from self_annotator.records import frozen_records, load_latest_query_records, published_hashes  # noqa: E402
from self_annotator.selection import (  # noqa: E402
    select_annotations,
    write_selection_outputs,
)
from self_annotator.consensus import (  # noqa: E402
    aggregate_records,
    write_aggregation_outputs,
)


def _validate_source(
    source_root: Path, config: dict[str, Any]
) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    manifest_path = source_root / "manifest.json"
    raw_path = source_root / "raw" / "responses.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Source manifest is missing: {manifest_path}")
    if not raw_path.is_file():
        raise FileNotFoundError(f"Source raw responses are missing: {raw_path}")
    source_manifest = require_run(load_json(manifest_path), "self_annotation")
    if source_manifest.get("status") not in {"completed", "completed_with_errors"}:
        raise ValueError("Source run must be completed before offline reaggregation")
    source_settings = source_manifest.get("settings", {})
    source_schema = source_settings.get("annotation_schema")
    if source_schema != config["annotation_schema"]:
        raise ValueError("Source annotation schema is incompatible with the active config")
    if source_settings.get("generation", {}).get("samples") != 5:
        raise ValueError("Source run must use the fixed five-sample protocol")

    if not all(source_settings.get(k) for k in ("dataset_id", "input_sha256")):
        raise ValueError("Missing source dataset identity")
    latest, _ = load_latest_query_records(raw_path, source_manifest, frozen_records(source_root, source_manifest))
    if len(latest) != source_settings["selected_count"]:
        raise ValueError("Missing raw answers for offline reaggregation")
    records = [latest[idx] for idx in sorted(latest)]
    return raw_path, records, source_manifest


def reaggregate_run(
    *, source_root: Path, run_id: str, config: dict[str, Any]
) -> dict[str, Any]:
    """Create an immutable derived run from archived raw responses."""

    validate_config(config)
    paths = build_self_annotation_run_paths(PROJECT_ROOT, config["output"], run_id)
    source_root = source_root.resolve()
    raw_path, raw_records, source_manifest = _validate_source(source_root, config)
    source_manifest_path = source_root / "manifest.json"
    raw_sha_before = sha256_file(raw_path)
    manifest_sha_before = sha256_file(source_manifest_path)

    if paths.root.exists():
        raise FileExistsError(f"Target run directory is not empty: {paths.root}")
    paths.root.mkdir(parents=True, exist_ok=False)
    settings = {
        "selected_count": len(raw_records),
        "dataset_id": source_manifest["settings"]["dataset_id"],
        "input_sha256": source_manifest["settings"]["input_sha256"],
        "annotation_schema": config["annotation_schema"],
        "consensus_schema": config["consensus_schema"],
        "generation": config["generation"],
        "aggregation": config["aggregation"],
        "source_run_id": source_manifest.get("run_id"),
        "source_raw_path": str(raw_path),
        "source_raw_sha256": raw_sha_before,
        "source_manifest_path": str(source_manifest_path),
        "source_manifest_sha256": manifest_sha_before,
        "network_called": False,
    }
    manifest: dict[str, Any] = {
        "schema_version": RUN_SCHEMA,
        "mode": "self_annotation",
        "provider": {"resolved": source_manifest["provider"]["resolved"]},
        "run_id": run_id,
        "run_kind": "offline_reaggregation",
        "template_sha256": source_manifest["template_sha256"],
        "prompts_sha256": source_manifest["prompts_sha256"],
        "status": "running",
        "created_at": utc_now(),
        "network_called": False,
        "settings": settings,
    }
    manifest["config_sha256"] = checkpoint_identity(manifest)
    atomic_write_json(paths.manifest, manifest)
    atomic_write_json(
        paths.raw / "source_reference.json",
        {
            "source_run_root": str(source_root),
            "source_raw_path": str(raw_path),
            "source_raw_sha256": raw_sha_before,
            "source_manifest_path": str(source_manifest_path),
            "source_manifest_sha256": manifest_sha_before,
            "source_record_count": len(raw_records),
            "network_called": False,
        },
    )

    try:
        parsed = parse_raw_records(raw_records)
        atomic_write_jsonl(paths.parsed / "samples.jsonl", parsed)
        atomic_write_json(paths.parsed / "summary.json", build_parse_summary(parsed))

        consensus, audit, uncertainty = aggregate_records(parsed, config["aggregation"])
        write_aggregation_outputs(paths.aggregated, consensus, audit, uncertainty)
        formal, decisions = select_annotations(consensus)
        write_selection_outputs(
            paths.selected,
            formal,
            decisions,
            annotation_schema=config["annotation_schema"],
            consensus_schema=config["consensus_schema"],
            dataset_id=settings["dataset_id"],
            source_sha256=settings["input_sha256"],
        )

        if (
            sha256_file(raw_path) != raw_sha_before
            or sha256_file(source_manifest_path) != manifest_sha_before
        ):
            raise RuntimeError("Source files changed during offline reaggregation")
        manifest.update(
            {
                "status": "completed",
                "completed_at": utc_now(),
                "source_unchanged": True,
                **published_hashes(paths),
                "summary": {
                    "source_records": len(raw_records),
                    "parsed_samples": len(parsed),
                    "consensus_records": len(consensus),
                    "formal_annotations": len(formal),
                },
            }
        )
        atomic_write_json(paths.manifest, manifest)
        return manifest
    except Exception as error:
        manifest.update(
            {
                "status": "failed",
                "failed_at": utc_now(),
                "error": {"type": error.__class__.__name__, "message": str(error)},
            }
        )
        atomic_write_json(paths.manifest, manifest)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "config" / "self_annotator_qwen.json"
    )
    args = parser.parse_args()

    config_path = resolve_project_path(PROJECT_ROOT, args.config)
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
