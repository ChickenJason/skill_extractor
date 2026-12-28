"""Whole-answer fallback after the common, baseline-independent decision."""

from fractions import Fraction

from common.consensus import canonical_prediction
from common.io_utils import require


def checked_baseline(record):
    status = record.get("baseline_status")
    require("baseline_prediction" in record, "Missing baseline prediction")
    value = record["baseline_prediction"]
    if status == "complete":
        return canonical_prediction(record["sentence"], value)
    require(status in ("pending", "request_error", "format_error") and value is None,
            "Invalid baseline state or prediction")
    return None


def answer_vote(samples):
    candidates = {}
    for sample in sorted(samples, key=lambda row: row["sample_id"]):
        key = tuple(sorted((s["start"], s["end"]) for s in sample["prediction"]["spans"]))
        if key not in candidates:
            candidates[key] = {"prediction": sample["prediction"], "votes": 0, "first": sample["sample_id"]}
        candidates[key]["votes"] += 1
    if not candidates:
        raise ValueError("No valid answers")
    most = max(c["votes"] for c in candidates.values())
    finalists = [key for key, c in candidates.items() if c["votes"] == most]
    step = "single_valid" if len(samples) == 1 else "votes"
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
        step = "jaccard" if len(finalists) == 1 else "sample_id"
    winner = min(finalists, key=lambda key: candidates[key]["first"])
    choice = candidates[winner]
    return choice["prediction"], {"winner_sample_id": choice["first"],
                                  "answer_votes": choice["votes"], "tie_break": step}


def final_answer(record, rows, result):
    baseline = checked_baseline(record)
    valid = [rows[i] for i in result.valid_sample_indexes]
    extra = dict(winner_sample_id=None, answer_votes=None, tie_break=None)
    if result.status in ("accepted", "negative"):
        source = "consensus"
        prediction = canonical_prediction(record["sentence"], {
            "has_skill": result.has_skill, "spans": result.accepted_span_details,
        })
    elif valid:
        source = "answer_vote"
        chosen, extra = answer_vote(valid)
        prediction = canonical_prediction(record["sentence"], chosen)
    elif baseline is not None:
        prediction, source = baseline, "baseline"
    else:
        prediction, source = None, None
    votes = result.existence_consensus.copy()
    outcome = votes.pop("outcome")
    intervals = {(s["start"], s["end"]) for s in prediction["spans"]} if prediction else set()
    audit = dict(
        idx=record["idx"], **votes, existence_outcome=outcome, consensus_status=result.status,
        reasons=result.reasons, accepted_span_details=result.accepted_span_details,
        weighting_applied=result.weighting_applied, weighting_skip_reason=result.weighting_skip_reason,
        locked_span_count=len(result.locked_coordinates),
        lost_locked_span_count=len(result.locked_coordinates - intervals),
        positive_to_negative=outcome == "positive" and prediction is not None and not intervals,
        final_status="complete" if prediction is not None else "technical_error",
        final_source=source, fallback_used=source in ("answer_vote", "baseline"),
        no_prediction_reason=None if prediction is not None else "no_valid_sample_or_baseline",
        baseline_eligible=baseline is not None, **extra,
    )
    return prediction, audit
