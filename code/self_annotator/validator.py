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


def _check_evidence(paths, manifest, expected):
    check_artifact(paths.aggregated / "aggregation_audit.jsonl",
                   manifest.get("aggregation_audit_sha256"))
    # Standalone validation replays the parsed evidence. During incremental publication
    # the runner already holds the merged projections and needn't vote unchanged rows.
    if expected is None:
        expected = aggregate_records(read_jsonl(paths.parsed / "samples.jsonl"),
                                     manifest["settings"]["aggregation"])
    keys = ("consensus_sha256", "aggregation_audit_sha256", "audit_sha256")
    for key, records in zip(keys, expected, strict=True):
        if jsonl_sha256(records) != manifest[key]:
            raise ValueError(f"Consensus evidence differs from parsed samples: {key}")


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
    settings = manifest["settings"]
    decisions = checked_decisions(paths.selected / "decisions.jsonl", manifest,
                                  paths.aggregated / "uncertainty_audit.jsonl")
    check_artifact(paths.parsed / "samples.jsonl", manifest.get("parsed_sha256"))
    consensus = paths.aggregated / "consensus.jsonl"
    check_artifact(consensus, manifest.get("consensus_sha256"))
    rows = sorted(read_jsonl(consensus), key=lambda row: row["idx"])
    expected_decisions = decision_records(rows, settings["dataset_id"], settings["input_sha256"])
    if sha256_json(decisions) != sha256_json(expected_decisions):
        raise ValueError("Selected decisions differ from published consensus")
    if publishing and expected_aggregation is None:
        check_artifact(paths.aggregated / "aggregation_audit.jsonl", manifest["aggregation_audit_sha256"])
    else:
        _check_evidence(paths, manifest, expected_aggregation)
    path = paths.selected / "annotations.json"
    check_artifact(path, manifest.get("annotations_sha256"))
    annotations = load_json(path)
    expected = annotation_records(
        (row for row in decisions if row["status"] in ("accepted", "negative")),
        settings["dataset_id"], settings["input_sha256"],
    )
    # JSON distinguishes an integer label or index from an equal Python boolean.
    if sha256_json(annotations) != sha256_json(expected):
        raise ValueError("Formal annotations differ from selected decisions")
    summary = load_json(paths.selected / "summary.json")
    summary.pop("updated_at", None)
    if sha256_json(summary) != sha256_json(summary_fields(
            annotations, decisions, settings["annotation_schema"], settings["consensus_schema"])):
        raise ValueError("Formal annotation count differs from selected summary")
    dataset_id = settings.get("dataset_id")
    return {
        "run_id": paths.root.name,
        "status": "valid",
        "records": len(decisions),
        "formal": len(annotations),
        "dataset_id": dataset_id,
        "decisions_sha256": manifest["decisions_sha256"],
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
