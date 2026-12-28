"""One terminal observation for each original sample position."""

from dataclasses import dataclass
from typing import Any

from common.io_utils import require


@dataclass(frozen=True)
class Sample:
    sample_index: int
    prediction: dict | None = None
    error: str | None = None


def canonical_prediction(sentence, prediction):
    require(isinstance(prediction, dict) and type(prediction.get("has_skill")) is bool,
            "Prediction must have boolean has_skill")
    spans = prediction.get("spans")
    require(isinstance(spans, list) and prediction["has_skill"] == bool(spans),
            "Prediction has_skill/spans mismatch")
    cleaned = []
    for span in spans:
        require(isinstance(span, dict), "Invalid span")
        start, end = span.get("start"), span.get("end")
        require(type(start) is int and type(end) is int and 0 <= start < end <= len(sentence),
                "Invalid span offsets")
        require(span.get("text") == sentence[start:end] and bool(span["text"].strip()),
                "Span text differs from the original sentence")
        cleaned.append({"start": start, "end": end, "text": span["text"]})
    cleaned.sort(key=lambda s: (s["start"], s["end"]))
    require(all(a["end"] <= b["start"] for a, b in zip(cleaned, cleaned[1:])),
            "Overlapping spans")
    return {"has_skill": bool(cleaned), "spans": cleaned}


def validate_samples(samples, sentence, total_samples, idx):
    require(type(idx) is int and isinstance(sentence, str), "Invalid consensus idx/sentence")
    require(type(total_samples) is int and total_samples > 0, "Invalid total_samples")
    require(len(samples) == total_samples and all(
        isinstance(s, Sample) and type(s.sample_index) is int for s in samples
    ), "Invalid sample count or index")
    valid, invalid = [], []
    for index, sample in enumerate(sorted(samples, key=lambda s: s.sample_index)):
        require(index == sample.sample_index, "Missing or duplicate sample_index")
        if sample.error is not None:
            require(sample.prediction is None and isinstance(sample.error, str) and sample.error,
                    "Invalid sample error")
            invalid.append({"sample_index": index, "reason": sample.error})
            continue
        prediction = canonical_prediction(sentence, sample.prediction)
        for span in prediction["spans"]:
            span["label_id"] = f"span:{idx}:{span['start']}:{span['end']}"
        valid.append((index, prediction))
    return valid, invalid


def label_evidence(
    valid_samples: list[tuple[int, dict[str, Any]]]
) -> list[dict[str, Any]]:
    evidence: dict[tuple[int, int], dict[str, Any]] = {}
    for sample_index, annotation in valid_samples:
        for span in annotation["spans"]:
            key = (span["start"], span["end"])
            label = evidence.setdefault(
                key,
                {
                    "label_id": span["label_id"],
                    "text": span["text"],
                    "start": span["start"],
                    "end": span["end"],
                    "sample_indexes": [],
                },
            )
            label["sample_indexes"].append(sample_index)
    labels = []
    for label in evidence.values():
        label["sample_indexes"].sort()
        label["exact_votes"] = len(label["sample_indexes"])
        labels.append(label)
    return sorted(labels, key=lambda item: (item["start"], item["end"]))


def uncertainty_record(
    idx: int,
    valid_samples: list[tuple[int, dict[str, Any]]],
) -> dict[str, Any]:
    """Keep the sample evidence needed to score demonstrations against consensus."""
    ordered = sorted(valid_samples, key=lambda item: item[0])
    return {
        "idx": idx,
        "valid_sample_indexes": [index for index, _ in ordered],
        "sample_label_ids": {
            str(index): sorted(span["label_id"] for span in annotation["spans"])
            for index, annotation in ordered
        },
    }
