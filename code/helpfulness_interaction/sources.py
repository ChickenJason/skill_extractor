"""Freeze the inputs needed for fresh Helpfulness conversations, without retrieval."""

from copy import deepcopy

from common.io_utils import load_json
from helpfulness_inference.AskQwen_helpfulness import STAGES
from trf_interaction.sources import indexed, required_jsonl, require


def validate_records(records):
    by_id = indexed(records, "Helpfulness sampling inputs")
    require(bool(by_id), "Empty Helpfulness sampling inputs")
    for record in records:
        idx = record["idx"]
        sentence = record.get("sentence")
        require(isinstance(sentence, str) and bool(sentence.strip()),
                f"Missing target sentence idx={idx}")
        prompts = record.get("prompts")
        require(isinstance(prompts, dict) and all(
            isinstance(prompts.get(stage), str) and prompts[stage].strip() for stage in STAGES
        ), f"Missing original three-stage prompts idx={idx}")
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
        require(record.get("baseline_status") in (
            "complete", "pending", "request_error", "format_error"
        ) and "baseline_prediction" in record, f"Invalid baseline state idx={idx}")
    return sorted(records, key=lambda row: row["idx"])


def source_inputs(source, limit):
    predictions = required_jsonl(source, "predictions.jsonl")
    statuses = required_jsonl(source, "statuses.jsonl")
    path = source / "prompts/records.json"
    require(path.is_file(), "Missing Helpfulness prompt snapshot; use a current v7 source")
    prompts = indexed(load_json(path), "Helpfulness prompts")
    records = []
    for idx in sorted(predictions)[:limit]:
        require(idx in prompts and idx in statuses, f"Missing Helpfulness source record idx={idx}")
        query, saved = predictions[idx], prompts[idx]
        require(saved.get("sentence") == query.get("sentence"),
                f"Helpfulness prompt sentence differs idx={idx}")
        evidence = saved.get("retrieval")
        require(isinstance(evidence, dict) and "demonstrations" in evidence,
                f"Missing Helpfulness examples idx={idx}")
        require("prediction" in query, f"Missing baseline prediction field idx={idx}")
        records.append({
            "idx": idx, "sentence": query["sentence"],
            "prompt_version": saved.get("prompt_version"),
            "prompts": deepcopy(saved.get("prompts")),
            "example_id_map": deepcopy(saved.get("example_id_map")),
            "retrieval": {"demonstrations": deepcopy(evidence["demonstrations"])},
            "baseline_status": statuses[idx].get("status"),
            "baseline_prediction": deepcopy(query["prediction"]),
        })
    records = validate_records(records)
    for record in records:
        record["retrieval"]["demonstrations"] = [
            {key: demo[key] for key in ("idx", "sentence", "pseudo_annotation")}
            for demo in record["retrieval"]["demonstrations"]
        ]
    return records
