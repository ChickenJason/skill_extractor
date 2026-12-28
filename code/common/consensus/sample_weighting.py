"""Sentence-level agreement of positive samples, independent of span selection."""

from fractions import Fraction
from itertools import combinations

from .intervals import span_iou


def match_spans(left, right, pair_iou):
    """Greedily pair intervals. The caller orders samples by original sample index."""
    threshold = pair_iou if isinstance(pair_iou, Fraction) else Fraction(str(pair_iou))
    pairs = []
    for a in left:
        for b in right:
            score = span_iou(a, b)
            if score >= threshold:
                pairs.append(((a["start"], a["end"]), (b["start"], b["end"]), score))

    used_left, used_right = set(), set()
    matches = []
    for a, b, score in sorted(pairs, key=lambda pair: (-pair[2], pair[0], pair[1])):
        if a not in used_left and b not in used_right:
            matches.append((a, b, score))
            used_left.add(a)
            used_right.add(b)
    return matches


def soft_span_f1(left, right, matches):
    """Both inputs are positive. Unmatched predictions still count in the denominator."""
    return 2 * sum((score for _, _, score in matches), Fraction()) / (len(left) + len(right))


def displayed(value):
    return round(float(value), 6)


def compute_sample_weights(positive, pair_iou, *, include_audit=True):
    """Map original sample indices to exact weights, with optional JSON evidence."""
    if len(positive) < 2:
        raise ValueError("Weighting requires at least two positive samples")
    totals = {i: Fraction() for i in sorted(positive)}
    pairs = []
    for i, j in combinations(totals, 2):
        matches = match_spans(positive[i], positive[j], pair_iou)
        score = soft_span_f1(positive[i], positive[j], matches)
        totals[i] += score
        totals[j] += score
        if include_audit:
            pairs.append({
                "sample_indexes": [i, j],
                "matches": [{"left": list(a), "right": list(b), "iou": displayed(s)}
                            for a, b, s in matches],
                "soft_span_f1": displayed(score),
            })
    means = {i: total / (len(positive) - 1) for i, total in totals.items()}
    norm = sum(means.values())
    weights = {i: mean / norm if norm else Fraction(1, len(positive))
               for i, mean in means.items()}
    if not include_audit:
        return weights, {}
    return weights, {
        "weighting": "dynamic",
        "pairwise": pairs,
        "mean_agreement": {str(i): displayed(v) for i, v in means.items()},
        "fallback_reason": None if norm else "zero_agreement",
    }
