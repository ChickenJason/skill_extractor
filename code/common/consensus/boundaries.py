"""Check support once per family, then rank its observed boundaries by exact weight."""

from collections import Counter
from fractions import Fraction

from .intervals import components, span_iou
from .sample_weighting import displayed


def screen_families(idx, labels, q, params, *, include_audit=True):
    families = []
    for n, members in enumerate(components(labels, params["cluster_iou"])):
        counts = Counter(i for label in members for i in label["sample_indexes"])
        family = {}
        if include_audit:
            conflicts = sorted(i for i, count in counts.items() if count > 1)
            family.update(
                family_id=f"family:{idx}:{n}", members=[m["label_id"] for m in members],
                support=len(counts), sample_indexes=sorted(counts),
                conflict_sample_indexes=conflicts, candidates=[], winner_label_id=None,
            )
        else:
            conflicts = any(count > 1 for count in counts.values())
        families.append(family)
        if len(counts) < q:
            family["outcome"] = "audit_noise"
        elif conflicts:
            family.update(outcome="unresolved", reason="family_split_merge_conflict")
        else:
            family["outcome"] = "pending"
            if include_audit:
                family["candidates"] = [
                    {"label_id": m["label_id"], "eligible": True, "exclusion_reason": None}
                    for m in members
                ]
            else:
                # Reuse the component's labels and voter keys without building audit rows.
                family["sample_indexes"] = counts.keys()
                family["candidates"] = members
    return families


def resolve_boundary(family, labels, weights, minimum, *, include_audit=True):
    def support(indexes):
        return sum((weights[i] for i in indexes), Fraction())

    family["outcome"] = "unresolved"
    total = support(family["sample_indexes"])
    if include_audit:
        family["weighted_support"] = displayed(total)
    if total < minimum:
        family["reason"] = "family_insufficient_weighted_support"
        return None

    best = second = Fraction()
    winner = None
    for candidate in family["candidates"]:
        label = labels[candidate["label_id"]] if include_audit else candidate
        score = support(label["sample_indexes"])
        if include_audit:
            candidate["exact_weight"] = displayed(score)
            if not score:
                candidate.update(eligible=False, exclusion_reason="zero_exact_weight")
        if score > best:
            best, second, winner = score, best, label
        elif score > second:
            second = score

    # Positive family support guarantees at least one positive candidate.
    if second:
        margin = best - second
        if include_audit:
            family["margin"] = displayed(margin)
        if not margin:
            family["reason"] = "family_boundary_tie"
            return None
    family["outcome"] = "accepted"
    if include_audit:
        family["winner_label_id"] = winner["label_id"]
    return winner


def audit_neighbors(family, labels, weights, cluster_iou):
    """Report immediate cluster neighbors, including the candidate, after the vote."""
    members = [labels[key] for key in family["members"]]
    for candidate in family["candidates"]:
        label = labels[candidate["label_id"]]
        direct = sorted({i for other in members if span_iou(label, other) >= cluster_iou
                         for i in other["sample_indexes"]})
        candidate.update(direct_sample_indexes=direct, direct_support=len(direct),
                         direct_weight=displayed(sum(weights[i] for i in direct)))
