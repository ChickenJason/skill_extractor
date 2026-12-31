"""Read-only validation for a completed self-annotation run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from self_annotator.selection import annotation_records, decision_records, summary_fields  # noqa: E402
from self_annotator.records import (  # noqa: E402
    AttemptLog, check_artifact, check_reference, checked_decisions, frozen_records, verify_publication,
)
from self_annotator.config import load_annotation_run  # noqa: E402
from self_annotator.consensus import aggregate_records  # noqa: E402
from common.consensus.config import consensus_scope  # noqa: E402
from common.io_utils import (  # noqa: E402
    SelfAnnotationRunPaths,
    jsonl_sha256,
    load_json,
    read_jsonl,
    resolve_project_path,
    sha256_json,
)


@consensus_scope()
def validate(config_path: Path, run_id: str) -> dict[str, Any]:
    _, paths, manifest = load_annotation_run(PROJECT_ROOT, config_path, run_id)
    return _validate_files(paths, manifest)


def _check_evidence(paths, manifest, expected=None):
    """Replay local samples unless the publisher supplies its just-computed evidence."""
    if expected is None:
        expected = aggregate_records(read_jsonl(paths.parsed / "samples.jsonl"),
                                     manifest["settings"]["aggregation"])
    names = ("aggregated/consensus.jsonl", "aggregated/aggregation_audit.jsonl",
             "aggregated/uncertainty_audit.jsonl")
    for name, records in zip(names, expected, strict=True):
        if jsonl_sha256(records) != manifest["results_sha256"][name]:
            raise ValueError(f"Consensus evidence differs from parsed samples: {name}")
    return expected


@consensus_scope()
def validate_outputs(paths: SelfAnnotationRunPaths, manifest: dict[str, Any]) -> dict[str, Any]:
    verify_publication(manifest)
    return _validate_files(paths, manifest)


def _validate_files(paths, manifest, *, prompts=None):
    """Independently replay the files of an already checked publication."""
    if manifest["run_kind"] == "online":
        if prompts is None:
            prompts = frozen_records(paths.root, manifest)
        AttemptLog(paths.root, manifest, prompts).replay()
    else:
        check_reference(paths, manifest)
    return _validate_artifacts(paths, manifest)


def _validate_artifacts(paths, manifest, *, expected_aggregation=None, publishing=False):
    result = _validate_projections(paths, manifest)
    if not publishing or expected_aggregation is not None:
        _check_evidence(paths, manifest, expected_aggregation)
    return result


def _validate_projections(paths, manifest):
    """Check file digests and selection consistency independently of the vote replay."""
    settings = manifest["settings"]
    hashes = manifest["results_sha256"]
    decisions = checked_decisions(paths.selected / "decisions.jsonl", manifest,
                                  paths.aggregated / "uncertainty_audit.jsonl")
    for name in ("parsed/samples.jsonl", "aggregated/consensus.jsonl",
                 "aggregated/aggregation_audit.jsonl", "selected/annotations.json"):
        check_artifact(paths.root / name, hashes[name])
    rows = sorted(read_jsonl(paths.aggregated / "consensus.jsonl"), key=lambda row: row["idx"])
    expected_decisions = decision_records(rows, settings["dataset_id"], settings["input_sha256"])
    if sha256_json(decisions) != sha256_json(expected_decisions):
        raise ValueError("Selected decisions differ from published consensus")
    annotations = load_json(paths.selected / "annotations.json")
    expected = annotation_records(
        (row for row in decisions if row["status"] in ("accepted", "negative")),
        settings["dataset_id"], settings["input_sha256"],
    )
    # JSON distinguishes an integer label or index from an equal Python boolean.
    if sha256_json(annotations) != sha256_json(expected):
        raise ValueError("Formal annotations differ from selected decisions")
    summary_path = paths.selected / "summary.json"
    if manifest["run_kind"] == "online":
        check_artifact(summary_path, manifest["postprocessing"]["summary_sha256"])
    summary = load_json(summary_path)
    summary.pop("updated_at", None)
    if sha256_json(summary) != sha256_json(summary_fields(annotations, decisions)):
        raise ValueError("Formal annotation count differs from selected summary")
    return {
        "run_id": paths.root.name,
        "status": "valid",
        "records": len(decisions),
        "formal": len(annotations),
        "dataset_id": settings["dataset_id"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/self_annotator_qwen.json")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    try:
        result = validate(
            resolve_project_path(PROJECT_ROOT, args.config).resolve(), args.run_id
        )
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    except Exception as error:
        print(f"Self annotator validation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
