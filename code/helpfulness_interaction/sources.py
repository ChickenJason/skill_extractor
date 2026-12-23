"""Freeze the inputs needed for fresh Helpfulness conversations, without retrieval."""

from common.io_utils import indexed, require
from common.sampling_lifecycle import sampling_inputs, validate_inputs
from helpfulness_inference.core import MAX_REASON_WORDS, saved_stage3_prompt


def validate_records(records):
    records = validate_inputs(records)
    for record in records:
        idx = record["idx"]
        evidence = record.get("retrieval")
        require(isinstance(evidence, dict), f"Missing frozen examples idx={idx}")
        demos = evidence.get("demonstrations")
        indexed(demos, f"Helpfulness examples idx={idx}")
        for demo in demos:
            text = demo.get("sentence")
            require(isinstance(text, str) and bool(text.strip()),
                    f"Invalid example sentence idx={idx}")
            annotation = demo.get("pseudo_annotation")
            spans = annotation.get("spans") if isinstance(annotation, dict) else None
            require(isinstance(spans, list) and all(
                isinstance(span, dict) and isinstance(span.get("text"), str)
                and span["text"].strip() for span in spans
            ), f"Missing example skill texts idx={idx} demo={demo['idx']}")
        expected_mapping = [
            {"example_id": number, "demo_idx": demo["idx"]}
            for number, demo in enumerate(demos, start=1)
        ]
        require(record.get("example_id_map") == expected_mapping,
                f"Example mapping differs idx={idx}")
    return records


def source_inputs(source, limit, manifest):
    records = []
    for record, saved, demos in sampling_inputs(source, limit, manifest):
        record["example_id_map"] = saved.get("example_id_map")
        record["retrieval"] = {"demonstrations": demos}
        records.append(record)
    records = validate_records(records)
    for record in records:
        # New sampling runs use the current limit even with a pre-limit baseline.
        # Only update the final instruction, never text in a retrieved example.
        body, separator, check = record["prompts"]["stage2"].rpartition("\nOutput check: ")
        if separator:
            check = check.replace("one short sentence of at most 12 words",
                                  f"one short sentence of at most {MAX_REASON_WORDS} words")
        record["max_reason_words"] = MAX_REASON_WORDS
        record["prompts"] = {**record["prompts"], "stage2": body + separator + check,
                             "stage3": saved_stage3_prompt(record)}
        record["retrieval"]["demonstrations"] = [
            {key: demo[key] for key in ("idx", "sentence", "pseudo_annotation")}
            for demo in record["retrieval"]["demonstrations"]
        ]
    return records
