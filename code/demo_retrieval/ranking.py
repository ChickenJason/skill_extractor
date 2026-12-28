"""Score self-annotated examples and rank semantic neighbors."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

from common.io_utils import read_jsonl


SPAN_RULES = ("span_f1", "span_jaccard")
RANKING_RULES = ("exact_votes", *SPAN_RULES)
MIN_VALID_VOTES = 3
RANKING_VERSION = "skill-trf-ranking-v3"
V2_METADATA = {
    "ranking_version": "skill-trf-ranking-v2",
    "tie_break": "score_desc, similarity_desc, idx_asc",
}


def ranking_metadata(rule: str) -> dict[str, str]:
    """Keep the original metadata for the unchanged exact-vote ranking."""
    if rule == "exact_votes":
        return V2_METADATA.copy()
    if rule not in SPAN_RULES:
        raise ValueError(f"Unknown ranking rule: {rule}")
    return {
        "ranking_version": RANKING_VERSION,
        "tie_break": "score_desc, valid_votes_desc, similarity_desc, idx_asc",
    }


def cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _vote(value: Any, field: str, idx: int) -> int:
    number = value.get(field) if isinstance(value, dict) else None
    if type(number) is not int or number < 0:
        raise ValueError(f"Decision idx={idx} has invalid {field}")
    return number


def _reported_votes(consensus: Any) -> dict[str, int | None]:
    """Preserve optional vote counts in retrieval evidence without requiring them to score."""
    counts = {}
    for field in ("valid_votes", "has_skill_votes", "no_skill_votes"):
        value = consensus.get(field) if isinstance(consensus, dict) else None
        counts[field] = value if type(value) is int and value >= 0 else None
    return counts


def score_decision(decision: dict[str, Any]) -> dict[str, Any]:
    """Raw mean exact votes for positives; no-skill votes for negatives."""

    idx = decision["idx"]
    status = decision["status"]
    consensus = decision.get("existence_consensus")
    if status == "accepted":
        details = decision.get("accepted_span_details")
        if not isinstance(details, list) or not details:
            raise ValueError(f"Accepted decision idx={idx} lacks accepted_span_details")
        exact_votes = [_vote(item, "exact_votes", idx) for item in details]
        exact_mean = sum(exact_votes) / len(exact_votes)
        return {
            "ranking_rule": "exact_votes",
            "formula": "mean(accepted_span_details[].exact_votes)",
            **_reported_votes(consensus),
            "accepted_span_exact_votes": exact_votes,
            "accepted_by": [item.get("accepted_by") for item in details],
            "mean_exact_votes": exact_mean,
            "score": exact_mean,
        }
    if status == "negative":
        if decision.get("accepted_span_details") != []:
            raise ValueError(f"Negative decision idx={idx} must have no accepted spans")
        return {
            "ranking_rule": "exact_votes",
            "formula": "no_skill_votes",
            **_reported_votes(consensus),
            "score": float(_vote(consensus, "no_skill_votes", idx)),
        }
    raise ValueError(f"Cannot score decision status {status!r} for idx={idx}")


def _set_score(sample: set[str], final: set[str], rule: str) -> Fraction:
    # Equal means must tie even when computed from different numbers of votes.
    if not sample and not final:
        return Fraction(1)
    intersection = len(sample & final)
    if rule == "span_f1":
        return Fraction(2 * intersection, len(sample) + len(final))
    return Fraction(intersection, len(sample | final))


def _check_audit_identity(decision: dict[str, Any], audit: dict[str, Any]) -> None:
    """Join by idx and cross-check redundant fields."""
    idx = decision["idx"]
    if (type(audit.get("idx")) is not int or audit["idx"] != idx
            or any(key in audit and audit[key] != decision.get(key) for key in ("sentence", "status"))):
        raise ValueError(f"Uncertainty audit does not match decision idx={idx}")


def score_span_sets(
    decision: dict[str, Any], audit: dict[str, Any], rule: str,
) -> dict[str, Any]:
    """Average only valid sample-to-final comparisons, including valid empty sets."""

    if rule not in SPAN_RULES:
        raise ValueError(f"Unknown span-set ranking rule: {rule}")
    idx = decision["idx"]
    _check_audit_identity(decision, audit)
    consensus = decision.get("existence_consensus")
    valid = _vote(consensus, "valid_votes", idx)
    invalid = _vote(consensus, "invalid_votes", idx)
    indexes = audit.get("valid_sample_indexes")
    sample_labels = audit.get("sample_label_ids")
    if (valid == 0
            or not isinstance(indexes, list) or len(indexes) != valid
            or any(type(index) is not int or index < 0 for index in indexes)
            or len(set(indexes)) != valid or not isinstance(sample_labels, dict)
            or set(sample_labels) != {str(index) for index in indexes}):
        raise ValueError(f"Uncertainty audit has inconsistent sample indexes for idx={idx}")
    samples: dict[int, set[str]] = {}
    for index in indexes:
        labels = sample_labels[str(index)]
        if (not isinstance(labels, list) or any(not isinstance(label, str) or not label
                                                 for label in labels)
                or len(labels) != len(set(labels))):
            raise ValueError(f"Uncertainty audit has invalid labels for idx={idx}")
        samples[index] = set(labels)
    details = decision.get("accepted_span_details")
    if not isinstance(details, list):
        raise ValueError(f"Decision idx={idx} lacks accepted_span_details")
    final: set[str] = set()
    for detail in details:
        label_id = detail.get("label_id") if isinstance(detail, dict) else None
        if not isinstance(label_id, str) or not label_id or label_id in final:
            raise ValueError(f"Decision idx={idx} has invalid accepted label IDs")
        final.add(label_id)
    if (decision["status"] == "accepted") != bool(final):
        raise ValueError(f"Decision idx={idx} status disagrees with accepted spans")
    per_sample = [_set_score(samples[index], final, rule) for index in indexes]
    return {
        "ranking_rule": rule,
        "formula": f"sum(valid_sample_to_final_{rule}) / valid_votes",
        **_reported_votes(consensus),
        "invalid_votes": invalid,
        "per_sample": [{"sample_index": index, "score": float(value)}
                       for index, value in zip(indexes, per_sample)],
        "score": float(sum(per_sample) / valid),
    }


def load_span_scores(
    path: Path, decisions: dict[int, dict[str, Any]], rule: str,
) -> dict[int, dict[str, Any]]:
    audits: dict[int, dict[str, Any]] = {}
    for item in read_jsonl(path):
        idx = item.get("idx") if isinstance(item, dict) else None
        if type(idx) is not int or idx in audits or idx not in decisions:
            raise ValueError(f"Uncertainty audit has unknown or duplicate idx: {idx!r}")
        audits[idx] = item
    if set(audits) != set(decisions):
        raise ValueError("Uncertainty audit does not cover every example idx")
    scores = {}
    for idx, decision in decisions.items():
        # Never promote an abstention or a decision below the minimum to an example.
        if (decision["status"] in {"accepted", "negative"}
                and _vote(decision.get("existence_consensus"), "valid_votes", idx) >= MIN_VALID_VOTES):
            audit = audits[idx]
            scores[idx] = score_span_sets(decision, audit, rule)
            votes = decision["existence_consensus"]
            if (votes["valid_votes"] + votes["invalid_votes"] != 5
                    or any(i >= 5 for i in audit["valid_sample_indexes"])):
                raise ValueError(f"Invalid five-sample audit positions for idx={idx}")
            label_sets = list(audit["sample_label_ids"].values())
            for span in decision["accepted_span_details"]:
                exact = sum(span["label_id"] in labels for labels in label_sets)
                if not exact or ("exact_votes" in span and _vote(span, "exact_votes", idx) != exact):
                    raise ValueError(f"Uncertainty audit disagrees with exact_votes for idx={idx}")
        else:
            _check_audit_identity(decision, audits[idx])
    return scores


def _selection_key(item: dict[str, Any]) -> tuple[float, int, float, int]:
    evidence = item["consistency"]
    votes = evidence["valid_votes"] if evidence.get("ranking_rule") in SPAN_RULES else 0
    return -evidence["score"], -votes, -item["similarity"], item["idx"]


def rank_examples(
    query: dict[str, Any], inputs: dict[str, Any], *, neighbors: int, examples: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    query_vector = inputs["query_vectors"][query["idx"]]
    candidates = []
    for demo in inputs["demos"]:
        if query["idx"] == demo["idx"] and (
            inputs["same_dataset"] or query["sentence"] == demo["sentence"]
        ):
            continue
        candidates.append({
            "idx": demo["idx"],
            "sentence": demo["sentence"],
            "decision_status": demo["status"],
            "similarity": cosine(query_vector, inputs["demo_vectors"][demo["idx"]]),
            "consistency": demo["score_source"],
        })
    nearest = sorted(candidates, key=lambda item: (-item["similarity"], item["idx"]))[:neighbors]
    selected = sorted(nearest, key=_selection_key)[:examples]
    return nearest, selected
