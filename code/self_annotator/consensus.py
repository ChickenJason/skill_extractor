"""Adapt five parsed self-annotation samples to the public consensus API."""

from collections import defaultdict
from pathlib import Path
from typing import Any

from common.consensus import Sample, aggregate_consensus, canonical_prediction
from common.consensus.config import prepare_aggregation
from common.io_utils import atomic_write_jsonl, require

EXPECTED_SAMPLE_INDEXES = list(range(5))
VOTE_BASIS = "valid_votes"


def _group_samples(records: list[dict[str, Any]]) -> list[tuple[int, str, list[dict[str, Any]]]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    sentences: dict[int, str] = {}
    for record in records:
        idx = record.get("idx")
        sentence = record.get("sentence")
        sample_index = record.get("sample_index")
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise TypeError("Parsed sample idx must be an integer")
        if not isinstance(sentence, str):
            raise TypeError(f"Parsed sentence must be a string for idx={idx}")
        if idx in sentences and sentences[idx] != sentence:
            raise ValueError(f"Conflicting sentences for idx={idx}")
        if isinstance(sample_index, bool) or not isinstance(sample_index, int):
            raise TypeError(f"sample_index must be an integer for idx={idx}")
        sentences[idx] = sentence
        grouped[idx].append(record)

    result: list[tuple[int, str, list[dict[str, Any]]]] = []
    for idx in sorted(grouped):
        samples = sorted(grouped[idx], key=lambda item: item["sample_index"])
        actual = [sample["sample_index"] for sample in samples]
        if actual != EXPECTED_SAMPLE_INDEXES:
            raise ValueError(
                f"idx={idx} must contain exactly sample_index 0..4; found {actual}"
            )
        result.append((idx, sentences[idx], samples))
    return result


def annotation_sample(row, sentence):
    require(row.keys() <= {
        "idx", "sentence", "model", "sample_index", "request_status", "parse_status", "parse_error",
        "recovery_methods", "reconstruction_status", "source_edit_summary", "source_format", "annotation",
    }, "Unexpected parsed sample fields")
    index = row["sample_index"]
    request, parsed = row.get("request_status"), row.get("parse_status")
    require(request in ("ok", "failed") and parsed in ("ok", "recovered", "failed"),
            "Invalid request or parse status")
    if request == "failed" or parsed == "failed":
        require(row.get("annotation") is None and parsed == "failed", "Failed sample has an answer")
        return Sample(index, error=row.get("parse_error") or "parse_failed")
    value = row.get("annotation")
    flag = value.get("has_skill") if isinstance(value, dict) else None
    if type(flag) is not int or flag not in (0, 1):
        return Sample(index, error="annotation.has_skill must be 0 or 1")
    try:
        pred = canonical_prediction(sentence, {"has_skill": bool(flag), "spans": value.get("spans")})
    except ValueError as exc:
        return Sample(index, error=str(exc))
    return Sample(index, pred)


def aggregate_sentence(idx, sentence, samples, aggregation, *, include_audit=True):
    result = aggregate_consensus(
        idx=idx, sentence=sentence, samples=[annotation_sample(s, sentence) for s in samples],
        total_samples=5, config=aggregation, include_audit=include_audit,
    )
    row = {"idx": idx, "sentence": sentence, "status": result.status,
           "has_skill": int(result.has_skill) if result.has_skill is not None else None,
           "spans": [s["text"] for s in result.accepted_span_details],
           "existence_consensus": result.existence_consensus, "reasons": result.reasons,
           "accepted_span_details": result.accepted_span_details}
    return row, result.audit, result.uncertainty


def aggregate_records(
    records: list[dict[str, Any]], aggregation: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    consensus_records: list[dict[str, Any]] = []
    audit_records: list[dict[str, Any]] = []
    uncertainty_records: list[dict[str, Any]] = []
    rules = prepare_aggregation(aggregation)
    for idx, sentence, samples in _group_samples(records):
        consensus, audit, uncertainty = aggregate_sentence(
            idx, sentence, samples, rules,
        )
        consensus_records.append(consensus)
        audit_records.append(audit)
        uncertainty_records.append(uncertainty)
    return consensus_records, audit_records, uncertainty_records


def write_aggregation_outputs(
    output_dir: Path,
    consensus_records: list[dict[str, Any]],
    audit_records: list[dict[str, Any]],
    uncertainty_records: list[dict[str, Any]],
) -> None:
    atomic_write_jsonl(output_dir / "consensus.jsonl", consensus_records)
    atomic_write_jsonl(output_dir / "aggregation_audit.jsonl", audit_records)
    atomic_write_jsonl(output_dir / "uncertainty_audit.jsonl", uncertainty_records)
