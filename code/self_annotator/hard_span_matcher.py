"""Character IoU family matching for self-annotation and independent inference."""

from __future__ import annotations

import math
from collections import Counter
from fractions import Fraction
from itertools import combinations
from typing import Any


def _rounded(value: float) -> float:
    return round(value, 6)


def positive_overlap(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return max(int(left["start"]), int(right["start"])) < min(
        int(left["end"]), int(right["end"])
    )


def character_iou(left: dict[str, Any], right: dict[str, Any]) -> tuple[int, int, float]:
    """Return intersection length, union length, and IoU of half-open character intervals."""
    left_start, left_end = int(left["start"]), int(left["end"])
    right_start, right_end = int(right["start"]), int(right["end"])
    left_length, right_length = left_end - left_start, right_end - right_start
    if left_length <= 0 or right_length <= 0:
        raise ValueError("IoU spans must have positive character length")
    intersection = max(0, min(left_end, right_end) - max(left_start, right_start))
    union = left_length + right_length - intersection
    return intersection, union, intersection / union


def _validate_member(member: dict[str, Any]) -> None:
    for field in ("label_id", "text", "start", "end", "exact_votes", "sample_indexes"):
        if field not in member:
            raise ValueError(f"hard-match member is missing {field}")
    if not isinstance(member["label_id"], str) or not member["label_id"]:
        raise TypeError("hard-match label_id must be a non-empty string")
    if not isinstance(member["text"], str) or not member["text"]:
        raise TypeError("hard-match text must be a non-empty string")
    start, end = member["start"], member["end"]
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (start, end)):
        raise TypeError("hard-match offsets must be integers")
    if start < 0 or end <= start:
        raise ValueError("hard-match span must have positive character length")
    exact_votes = member["exact_votes"]
    if isinstance(exact_votes, bool) or not isinstance(exact_votes, int) or exact_votes < 1:
        raise TypeError("hard-match exact_votes must be a positive integer")
    indexes = member["sample_indexes"]
    if not isinstance(indexes, list) or any(
        isinstance(index, bool) or not isinstance(index, int) for index in indexes
    ):
        raise TypeError("hard-match sample_indexes must be integer lists")
    if len(indexes) != len(set(indexes)):
        raise ValueError("hard-match sample_indexes must be unique")
    if exact_votes != len(indexes):
        raise ValueError("hard-match exact_votes must equal sample index support")


def _match_by_overlap_votes(members, sample_indexes, threshold, required_votes, *, include_audit):
    """Score one observation per supporting sample, preserving exact ties."""
    counts = Counter(index for member in members for index in member["sample_indexes"])
    conflicts = sorted(index for index, count in counts.items() if count > 1)
    audit = {}
    if include_audit:
        audit = {
            "overlap_metric": "character_iou",
            "iou_threshold": threshold,
            "required_overlap_votes": required_votes,
            "winner_selection_rule": ["overlap_votes_desc", "average_iou_desc", "exact_votes_desc"],
            "conflicting_sample_indexes": conflicts,
            "comparisons": [],
            "candidate_rankings": [],
        }
    if conflicts:
        return {**audit, "accepted": False, "reason": "family_split_merge_conflict",
                "winner_label_id": None}

    # Own supporters contribute IoU 1. Each other distinct boundary contributes
    # once for every sample that chose it, including IoUs below the vote cutoff.
    cutoff = Fraction(str(threshold))
    votes = {m["label_id"]: m["exact_votes"] for m in members}
    totals = {key: Fraction(count) for key, count in votes.items()}
    for left, right in combinations(members, 2):
        intersection, union, _ = character_iou(left, right)
        score = Fraction(intersection, union)
        passed = score >= cutoff
        for candidate, other in ((left, right), (right, left)):
            key = candidate["label_id"]
            totals[key] += score * other["exact_votes"]
            if passed:
                votes[key] += other["exact_votes"]
        if include_audit:
            audit["comparisons"].append({
                "left_label_id": left["label_id"], "right_label_id": right["label_id"],
                "overlap_characters": intersection, "union_characters": union,
                "iou": _rounded(float(score)), "passed": passed,
            })

    # Compare fractions before rounding. Neither input order nor length breaks ties.
    scores = {}
    for member in members:
        key = member["label_id"]
        scores[key] = (votes[key], totals[key] / len(sample_indexes), member["exact_votes"])
    best = max(scores.values())
    leaders = [key for key, score in scores.items() if score == best]
    if include_audit:
        audit["candidate_rankings"] = [
            {"label_id": key, "overlap_votes": support, "average_iou": _rounded(float(mean)),
             "exact_votes": exact, "eligible": support >= required_votes}
            for key, (support, mean, exact) in sorted(scores.items(), key=lambda item: item[1], reverse=True)
        ]
    if best[0] < required_votes:
        reason = "family_insufficient_overlap_votes"
    elif len(leaders) > 1:
        reason = "family_boundary_tie"
        if include_audit:
            audit["tied_label_ids"] = sorted(leaders)
    else:
        return {**audit, "accepted": True, "reason": "family_hard_match", "winner_label_id": leaders[0]}
    return {**audit, "accepted": False, "reason": reason, "winner_label_id": None}


def hard_match_family(
    members: list[dict[str, Any]],
    *,
    sample_indexes: list[int],
    valid_sample_count: int,
    exact_accept_votes: float,
    min_family_support: float,
    config: dict[str, Any],
    total_samples: int = 5,
    include_audit: bool = True,
    validated: bool = False,
) -> dict[str, Any]:
    """Choose a model span using the configured family boundary policy."""

    base = {"accepted": False, "reason": "hard_match_validation_failed", "winner_label_id": None}
    try:
        if config.get("overlap_metric") != "character_iou":
            raise ValueError("hard-match overlap_metric must be character_iou")
        if config.get("selection_rule") != "overlap_votes":
            raise ValueError("Unknown hard-match selection_rule")
        if not validated:
            if type(total_samples) is not int or total_samples < 1:
                raise ValueError("total_samples must be a positive integer")
            if isinstance(valid_sample_count, bool) or not isinstance(valid_sample_count, int):
                raise TypeError("valid_sample_count must be an integer")
            # Votes use V. Keep N for checking original sample indexes after failures.
            if not 3 <= valid_sample_count <= total_samples:
                raise ValueError(f"hard match requires at least 3 and at most {total_samples} valid samples")
            minimum_support = 3 * valid_sample_count / 5
            if exact_accept_votes != minimum_support:
                raise ValueError(f"exact_accept_votes must be exactly {minimum_support}")
            if min_family_support != minimum_support:
                raise ValueError(f"min_family_support must be exactly {minimum_support}")
            if (
                len(sample_indexes) != len(set(sample_indexes))
                or sample_indexes != sorted(sample_indexes)
                or any(type(index) is not int or index not in range(total_samples) for index in sample_indexes)
            ):
                raise ValueError(f"family sample indexes must be a sorted unique subset of 0..{total_samples - 1}")
            if len(sample_indexes) < min_family_support:
                raise ValueError("family support is below the hard-match threshold")
            if len(sample_indexes) > valid_sample_count:
                raise ValueError("family support cannot exceed the valid sample count")
            if len(members) < 2:
                raise ValueError("hard match requires at least two unique spans")
            for member in members:
                _validate_member(member)
            label_ids = [member["label_id"] for member in members]
            if len(label_ids) != len(set(label_ids)):
                raise ValueError("hard-match label_id values must be unique")
            contributed = sorted(
                {index for member in members for index in member["sample_indexes"]}
            )
            if contributed != sample_indexes:
                raise ValueError("family support must equal the contributing sample indexes")
            if max(int(member["exact_votes"]) for member in members) >= exact_accept_votes:
                raise ValueError("hard match cannot override an exact accepted span")

        threshold = config["iou_threshold"]
        if type(threshold) not in (int, float) or not 0 < threshold <= 1:
            raise ValueError("iou_threshold must be in (0, 1]")
        return _match_by_overlap_votes(
            members, sample_indexes, threshold, math.ceil(min_family_support), include_audit=include_audit,
        )
    except (KeyError, TypeError, ValueError, ArithmeticError) as error:
        return {**base, "validation_error": str(error)}
