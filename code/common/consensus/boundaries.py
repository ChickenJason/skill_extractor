"""Screen each original component once, then arbitrate qualifying boundaries."""

from collections import Counter
from fractions import Fraction

from .intervals import components, span_iou
from .sample_weighting import displayed


def screen_families(idx, labels, q, params):
    families = []
    for n, members in enumerate(components(labels, params["cluster_iou"])):
        counts = Counter(i for label in members for i in label["sample_indexes"])
        conflicts = sorted(i for i, count in counts.items() if count > 1)
        family = {
            "family_id": f"family:{idx}:{n}", "members": [m["label_id"] for m in members],
            "support": len(counts), "sample_indexes": sorted(counts),
            "conflict_sample_indexes": conflicts, "candidates": [], "winner_label_id": None,
            "outcome": "unresolved",
        }
        families.append(family)
        if len(counts) < q:
            family["outcome"] = "audit_noise"
        elif conflicts:
            family["reason"] = "family_split_merge_conflict"
        else:
            for candidate in members:
                direct = sorted({i for other in members
                                 if span_iou(candidate, other) >= params["direct_iou"]
                                 for i in other["sample_indexes"]})
                family["candidates"].append({
                    "label_id": candidate["label_id"], "direct_sample_indexes": direct,
                    "direct_support": len(direct), "eligible": len(direct) >= q,
                    "exclusion_reason": None if len(direct) >= q else "insufficient_direct_votes",
                })
            if any(c["eligible"] for c in family["candidates"]):
                family["outcome"] = "pending"
            else:
                family["reason"] = "family_insufficient_overlap_votes"
    return families


def resolve_boundary(family, labels, weights, minimum):
    def support(indexes):
        return sum((weights[i] for i in indexes), Fraction())

    family["outcome"] = "unresolved"
    total = support(family["sample_indexes"])
    family["weighted_support"] = displayed(total)
    if total < minimum:
        family["reason"] = "family_insufficient_weighted_support"
        return None

    eligible = []
    for c in family["candidates"]:
        if not c["eligible"]:
            continue
        direct = support(c["direct_sample_indexes"])
        c["direct_weight"] = displayed(direct)
        if direct < minimum:
            c.update(eligible=False, exclusion_reason="insufficient_direct_weight")
            continue
        label = labels[c["label_id"]]
        score = support(label["sample_indexes"])
        c["exact_weight"] = displayed(score)
        if not score:
            c.update(eligible=False, exclusion_reason="zero_exact_weight")
            continue
        eligible.append((score, label))
    if not eligible:
        family["reason"] = "family_insufficient_overlap_votes"
        return None
    eligible.sort(key=lambda item: item[0], reverse=True)
    if len(eligible) > 1:
        margin = eligible[0][0] - eligible[1][0]
        family["margin"] = displayed(margin)
        if not margin:
            family["reason"] = "family_boundary_tie"
            return None
    winner = eligible[0][1]
    family.update(outcome="accepted", winner_label_id=winner["label_id"])
    return winner
