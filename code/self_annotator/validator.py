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

from self_annotator.selection import annotation_records, decision_records  # noqa: E402
from self_annotator.records import check_artifact, checked_decisions  # noqa: E402
from self_annotator.config import load_annotation_run  # noqa: E402
from common.run_contract import require_run  # noqa: E402
from common.io_utils import (  # noqa: E402
    SelfAnnotationRunPaths,
    load_json,
    read_jsonl,
    resolve_project_path,
    sha256_json,
)


def validate(config_path: Path, run_id: str) -> dict[str, Any]:
    _, paths, manifest = load_annotation_run(PROJECT_ROOT, config_path, run_id)
    return validate_outputs(paths, manifest)


def validate_outputs(paths: SelfAnnotationRunPaths, manifest: dict[str, Any]) -> dict[str, Any]:
    require_run(manifest, "self_annotation")
    if manifest.get("status") not in {"completed", "completed_with_errors"}:
        raise ValueError("Self-annotation run is not completed")
    compatibility = manifest.get("compatibility", {})
    decisions = checked_decisions(paths.selected / "decisions.jsonl", manifest,
                                  paths.aggregated / "uncertainty_audit.jsonl")
    check_artifact(paths.parsed / "samples.jsonl", manifest.get("parsed_sha256"))
    consensus = paths.aggregated / "consensus.jsonl"
    check_artifact(consensus, manifest.get("consensus_sha256"))
    rows = sorted(read_jsonl(consensus), key=lambda row: row["idx"])
    expected_decisions = decision_records(rows, compatibility["dataset_id"], compatibility["input_sha256"])
    if sha256_json(decisions) != sha256_json(expected_decisions):
        raise ValueError("Selected decisions differ from published consensus")
    path = paths.selected / "annotations.json"
    check_artifact(path, manifest.get("annotations_sha256"))
    annotations = load_json(path)
    expected = annotation_records(
        (row for row in decisions if row["status"] in ("accepted", "negative")),
        compatibility["dataset_id"], compatibility["input_sha256"],
    )
    # JSON distinguishes an integer label or index from an equal Python boolean.
    if sha256_json(annotations) != sha256_json(expected):
        raise ValueError("Formal annotations differ from selected decisions")
    summary = load_json(paths.selected / "summary.json")
    if len(annotations) != summary.get("formal_annotations"):
        raise ValueError("Formal annotation count differs from selected summary")
    dataset_id = compatibility.get("dataset_id")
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
