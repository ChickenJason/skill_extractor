"""Prediction-only voting; audit-free consensus shares the self-annotator algorithm."""

from copy import deepcopy
from fractions import Fraction
import math

from self_annotator.consensus import aggregate_predictions, _validated_annotation
from trf_interaction.core import span_keys

VOTING_VERSION = "skill-trf-half-consensus-fallback-v4-iou"
DEFAULT_IOU_THRESHOLD = 0.5


def voting_configuration(total_samples, iou_threshold=DEFAULT_IOU_THRESHOLD):
    if type(total_samples) is not int or total_samples < 1:
        raise ValueError("total_samples must be a positive integer")
    if type(iou_threshold) not in (int, float) or not math.isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be finite and in (0, 1]")
    minimum_support = (total_samples + 1) // 2
    return {"version": VOTING_VERSION, "aggregation": {
        "min_valid_samples": minimum_support, "min_has_skill_votes": minimum_support,
        "min_no_skill_votes": (4 * total_samples + 4) // 5,
        "min_exact_candidate_votes": minimum_support, "min_exact_accept_votes": minimum_support,
        "min_family_candidate_votes": minimum_support, "hard_match_family_votes": minimum_support,
        "hard_match": {
            "overlap_metric": "character_iou", "iou_threshold": float(iou_threshold),
            "comparison_epsilon": 1e-12,
        },
    }}


def validated_prediction(prediction, sentence, idx=0):
    """Validate external checkpoints or a baseline once, without re-parsing model text."""
    if not isinstance(prediction, dict) or type(prediction.get("has_skill")) is not bool:
        return None
    annotation, _ = _validated_annotation({
        "parse_status": "ok", "annotation": {
            "has_skill": int(prediction["has_skill"]), "spans": prediction.get("spans"),
        }}, sentence, idx)
    if annotation is None or any(not span["text"].strip() for span in annotation["spans"]):
        return None
    return _prediction(annotation["spans"])


def _prediction(spans):
    return {"has_skill": bool(spans),
            "spans": [{key: span[key] for key in ("start", "end", "text")} for span in spans]}


def _winner(samples):
    candidates = {}
    for sample in sorted(samples, key=lambda row: row["sample_id"]):
        key = tuple(span_keys(sample["prediction"]))
        if key not in candidates:
            candidates[key] = {"prediction": sample["prediction"], "votes": 0, "first": sample["sample_id"]}
        candidates[key]["votes"] += 1
    if not candidates:
        return None
    most = max(c["votes"] for c in candidates.values())
    finalists = [key for key, c in candidates.items() if c["votes"] == most]
    if len(finalists) > 1:
        def agreement(key):
            left = set(key)
            return sum((c["votes"] * (Fraction(len(left & set(other)), len(left | set(other)))
                                     if left | set(other) else 1)
                        for other, c in candidates.items()), Fraction(0))
        # The common denominator (valid sample count) does not change the ordering.
        scores = {key: agreement(key) for key in finalists}
        best = max(scores.values())
        finalists = [key for key in finalists if scores[key] == best]
    winner = min(finalists, key=lambda key: candidates[key]["first"])
    return deepcopy(candidates[winner]["prediction"])


def vote_samples(samples, total_samples, *, sentence, idx=0, baseline=None, configuration=None):
    """Inputs are parsed predictions or predictions validated when loading checkpoints."""
    if len(samples) != total_samples or any(s["status"] == "pending" for s in samples):
        return None
    valid = [s for s in samples if s["status"] == "complete"]
    if not valid:
        return validated_prediction(baseline, sentence, idx)
    configuration = configuration or voting_configuration(total_samples)
    consensus = aggregate_predictions(
        idx, sentence, [(s["sample_id"] - 1, s["prediction"]) for s in valid],
        configuration["aggregation"], total_samples=total_samples)
    if consensus["status"] in ("accepted", "negative"):
        return _prediction(consensus["accepted_span_details"])
    return _winner(valid)

