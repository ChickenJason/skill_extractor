"""Equal-weight existence and exact votes precede any boundary weighting."""

from dataclasses import dataclass
from itertools import combinations, pairwise
from math import ceil
from typing import Sequence

from .boundaries import audit_neighbors, resolve_boundary, screen_families
from .config import _Rules, prepare_aggregation
from .intervals import positive_overlap
from .sample_weighting import compute_sample_weights, displayed
from .samples import Sample, label_evidence, uncertainty_record, validate_samples


@dataclass(frozen=True)
class ConsensusResult:
    idx: int
    status: str
    has_skill: bool | None
    existence_consensus: dict
    accepted_span_details: list
    reasons: list
    valid_sample_indexes: list
    locked_coordinates: frozenset
    weighting_applied: bool
    weighting_skip_reason: str | None
    audit: dict
    uncertainty: dict


def _detail(label, method):
    return {**{k: label[k] for k in ("label_id", "text", "start", "end", "exact_votes")},
            "accepted_by": method}


def aggregate_consensus(*, idx: int, sentence: str, samples: Sequence[Sample],
                        total_samples: int, config: dict | _Rules, include_audit=False) -> ConsensusResult:
    rules = config if isinstance(config, _Rules) else prepare_aggregation(config)
    params = rules.thresholds
    valid, invalid = validate_samples(samples, sentence, total_samples, idx)
    v = len(valid)
    positive = {i: row["spans"] for i, row in valid if row["has_skill"]}
    k = len(positive)
    q, r = ceil(v * params["min_support_ratio"]), ceil(v * params["min_no_skill_ratio"])
    votes = dict(valid_votes=v, invalid_votes=len(invalid), has_skill_votes=k,
                 no_skill_votes=v-k, required_support=q, required_no_skill=r)
    audit = dict(idx=idx, min_valid_samples=rules.raw["min_valid_samples"],
                 vote_thresholds={"min_has_skill_votes": q, "min_no_skill_votes": r},
                 invalid_samples=invalid, exact_labels=[], explained_variants=[],
                 families=[], accepted_span_conflicts=[]) if include_audit else {}
    locked = []
    skip = "existence_not_positive"

    def finish(status, reasons, details=None):
        votes.setdefault("outcome", status)
        if include_audit:
            audit.update(weighting_applied=skip is None, weighting_skip_reason=skip)
        return ConsensusResult(
            idx, status, {"accepted": True, "negative": False}.get(status), votes,
            details or [], reasons, [i for i, _ in valid],
            frozenset((s["start"], s["end"]) for s in locked), skip is None, skip,
            audit, uncertainty_record(idx, valid) if include_audit else {},
        )

    if v < rules.raw["min_valid_samples"]:
        return finish("abstained", ["insufficient_valid_samples"])
    if v-k >= r:
        return finish("negative", ["high_confidence_no_skill"])
    if k < q:
        return finish("unsolved", ["has_skill_no_consensus"])

    votes["outcome"] = "positive"
    labels = label_evidence(valid)
    locked = [s for s in labels if s["exact_votes"] >= q]
    residual = []
    for label in labels:
        exact = label["exact_votes"] >= q
        if include_audit:
            audit["exact_labels"].append({**label, "is_accepted": exact})
        if exact:
            continue
        if include_audit:
            covered = [s["label_id"] for s in locked if positive_overlap(s, label)]
            if covered:
                audit["explained_variants"].append(
                    {"label_id": label["label_id"], "explained_by_label_ids": covered})
                continue
        elif any(positive_overlap(s, label) for s in locked):
            continue
        residual.append(label)

    accepted = [_detail(s, "exact_vote") for s in locked]
    families = screen_families(idx, residual, q, params, include_audit=include_audit)
    pending = [f for f in families if f["outcome"] == "pending"]
    if pending:
        skip = None
        weights, evidence = compute_sample_weights(positive, params["pair_iou"],
                                                    include_audit=include_audit)
        if include_audit:
            audit["weight_evidence"] = {
                "positive_sample_indexes": sorted(positive),
                "weights": {str(i): displayed(weights[i]) for i in sorted(weights)}, **evidence,
            }
        by_id = {s["label_id"]: s for s in residual} if include_audit else None
        for family in pending:
            winner = resolve_boundary(family, by_id, weights, params["min_weighted_support"],
                                      include_audit=include_audit)
            if include_audit:
                audit_neighbors(family, by_id, weights, params["cluster_iou"])
            if winner:
                accepted.append(_detail(winner, "weighted_cluster"))
    elif not residual:
        skip = "no_residual_spans"
    elif all(f["outcome"] == "audit_noise" for f in families):
        skip = "noise_only"
    else:
        skip = "no_resolvable_family"

    accepted.sort(key=lambda s: (s["start"], s["end"]))
    if include_audit:
        conflicts = [[a["label_id"], b["label_id"]] for a, b in combinations(accepted, 2)
                     if positive_overlap(a, b)]
        audit.update(families=families, accepted_span_conflicts=conflicts)
    else:
        # Sorted intervals overlap if and only if an adjacent pair overlaps.
        conflicts = any(positive_overlap(a, b) for a, b in pairwise(accepted))
    reasons = sorted({f["reason"] for f in families if "reason" in f})
    if conflicts:
        reasons.append("accepted_span_conflict")
    if not accepted:
        reasons.append("positive_without_stable_span")
    if reasons:
        return finish("unsolved", reasons)
    return finish("accepted", ["all_span_families_resolved"], accepted)
