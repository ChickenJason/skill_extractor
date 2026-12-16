"""Project span XMLC consensus decisions into formal and reviewable outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from self_annotator.records import check_artifact, published_hashes  # noqa: E402
from self_annotator.config import load_annotation_run  # noqa: E402
from common.io_utils import (  # noqa: E402
    atomic_write_json,
    atomic_write_jsonl,
    read_jsonl,
    utc_now,
)


DECISION_STATUSES = ("accepted", "unsolved", "abstained", "negative")


def select_annotations(
    consensus_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    formal: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    seen_indexes: set[int] = set()

    for record in consensus_records:
        idx = record.get("idx")
        sentence = record.get("sentence")
        status = record.get("status")
        if not isinstance(idx, int) or isinstance(idx, bool):
            raise TypeError("Consensus idx must be an integer")
        if idx in seen_indexes:
            raise ValueError(f"Duplicate consensus idx: {idx}")
        if not isinstance(sentence, str):
            raise TypeError(f"Consensus sentence must be a string for idx={idx}")
        if status not in DECISION_STATUSES:
            raise ValueError(f"Unknown decision status for idx={idx}: {status!r}")
        seen_indexes.add(idx)

        has_skill = record.get("has_skill")
        spans = record.get("spans")
        if not isinstance(spans, list) or not all(isinstance(span, str) for span in spans):
            raise TypeError(f"Consensus spans must be strings for idx={idx}")
        if status == "accepted":
            if has_skill != 1 or not spans:
                raise ValueError(f"Accepted decision requires positive spans for idx={idx}")
            formal.append(
                {"idx": idx, "sentence": sentence, "has_skill": 1, "spans": spans}
            )
        elif status == "negative":
            if has_skill != 0 or spans:
                raise ValueError(f"Negative decision requires empty spans for idx={idx}")
            formal.append(
                {"idx": idx, "sentence": sentence, "has_skill": 0, "spans": []}
            )
        elif has_skill is not None or spans:
            raise ValueError(
                f"Unsolved and abstained decisions require null has_skill and no formal spans for idx={idx}"
            )

        decisions.append(record)

    formal.sort(key=lambda item: item["idx"])
    decisions.sort(key=lambda item: item["idx"])
    return formal, decisions


def annotation_records(formal, dataset_id, source_sha256):
    return [
        {"schema_version": "skill-annotation-record-v1", "dataset_id": dataset_id,
         "record_id": str(item["idx"]), "source_sha256": source_sha256,
         **{key: item[key] for key in ("idx", "sentence", "has_skill", "spans")}}
        for item in formal
    ]


def decision_records(decisions, dataset_id, source_sha256):
    return [
        {
            "schema_version": "demonstration-record-v1",
            "dataset_id": dataset_id,
            "record_id": str(item["idx"]),
            "source_sha256": source_sha256,
            **item,
        }
        for item in decisions
    ]


def write_selection_outputs(
    output_dir: Path,
    formal: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    *,
    annotation_schema: str,
    consensus_schema: str,
    dataset_id: str,
    source_sha256: str,
) -> None:
    formal = annotation_records(formal, dataset_id, source_sha256)
    decisions = decision_records(decisions, dataset_id, source_sha256)
    atomic_write_json(output_dir / "annotations.json", formal)
    atomic_write_jsonl(output_dir / "decisions.jsonl", decisions)
    write_selection_summary(output_dir, formal, decisions, annotation_schema, consensus_schema)


def write_selection_summary(
    output_dir: Path,
    formal: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    annotation_schema: str,
    consensus_schema: str,
) -> None:
    counts = {
        status: sum(item["status"] == status for item in decisions)
        for status in DECISION_STATUSES
    }
    atomic_write_json(
        output_dir / "summary.json",
        {
            "updated_at": utc_now(),
            "annotation_schema": annotation_schema,
            "consensus_schema": consensus_schema,
            "decisions": len(decisions),
            "statuses": counts,
            "formal_annotations": len(formal),
            "formal_positive_annotations": sum(item["has_skill"] == 1 for item in formal),
            "formal_negative_annotations": sum(item["has_skill"] == 0 for item in formal),
            "formal_positive_spans": sum(
                len(item["spans"]) for item in formal if item["has_skill"] == 1
            ),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "self_annotator_qwen.json",
    )
    args = parser.parse_args()

    config, paths, manifest = load_annotation_run(PROJECT_ROOT, args.config, args.run_id)
    check_artifact(paths.aggregated / "consensus.jsonl", manifest.get("consensus_sha256"))
    check_artifact(paths.aggregated / "uncertainty_audit.jsonl", manifest.get("audit_sha256"))
    check_artifact(paths.parsed / "samples.jsonl", manifest.get("parsed_sha256"))
    formal, decisions = select_annotations(
        read_jsonl(paths.aggregated / "consensus.jsonl")
    )
    write_selection_outputs(
        paths.selected,
        formal,
        decisions,
        annotation_schema=config["annotation_schema"],
        consensus_schema=config["consensus_schema"],
        dataset_id=manifest["compatibility"]["dataset_id"],
        source_sha256=manifest["compatibility"]["input_sha256"],
    )
    manifest.update(published_hashes(paths))
    atomic_write_json(paths.manifest, manifest)
    print(f"selected {len(formal)}/{len(decisions)} formal annotations -> {paths.selected}")


if __name__ == "__main__":
    main()
