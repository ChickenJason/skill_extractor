"""Freeze the inputs needed for fresh Helpfulness conversations, without retrieval."""

from common.io_utils import require
from common.sampling_lifecycle import sampling_inputs, validate_inputs


def validate_records(records):
    records = validate_inputs(records, "helpfulness")
    for record in records:
        idx = record["idx"]
        for demo in record["retrieval"]["demonstrations"]:
            text = demo.get("sentence")
            require(isinstance(text, str) and bool(text.strip()),
                    f"Invalid example sentence idx={idx}")
            annotation = demo.get("pseudo_annotation")
            spans = annotation.get("spans") if isinstance(annotation, dict) else None
            require(isinstance(spans, list) and all(
                isinstance(span, dict) and isinstance(span.get("text"), str)
                and span["text"].strip() for span in spans
            ), f"Missing example skill texts idx={idx} demo={demo['idx']}")
    return records


def source_inputs(source, limit, manifest):
    records = []
    for record, saved in sampling_inputs(source, manifest):
        record["example_id_map"] = saved.get("example_id_map")
        record["max_reason_words"] = saved.get("max_reason_words")
        records.append(record)
    records = validate_records(records)[:limit]
    for record in records:
        record["retrieval"] = {"demonstrations": [
            {key: demo[key] for key in ("idx", "sentence", "pseudo_annotation")}
            for demo in record["retrieval"]["demonstrations"]
        ]}
    return records
