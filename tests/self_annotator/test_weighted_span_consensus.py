"""Standalone fixtures for the weighted policy. No model or archived data is required."""

from unittest.mock import patch
from fractions import Fraction
from itertools import combinations

import pytest

from demo_retrieval.ranking import score_decision, score_span_sets
from common.consensus import load_consensus_config
from self_annotator.consensus import aggregate_records, aggregate_sentence
from common.consensus.sample_weighting import compute_sample_weights, match_spans, soft_span_f1
from self_annotator.selection import select_annotations
from tests.self_annotator.test_pipeline import PROJECT_ROOT, annotation, parsed_sample

POLICY = load_consensus_config()["aggregation"]


def samples(ranges, text="x" * 128, idx=1):
    return [parsed_sample(i, text, annotation(text, *coords) if coords is not None else None,
                          idx=idx, status="ok" if coords is not None else "failed") for i, coords in enumerate(ranges)]


def resolve(records, policy=POLICY, **kwargs):
    return aggregate_sentence(records[0]["idx"], records[0]["sentence"], records, policy, **kwargs)


def offsets(row):
    return [(s["start"], s["end"]) for s in row["accepted_span_details"]]


def packing_case():
    text = " " * 44 + "picking and packing orders with a hand scanner"
    picking, short, long, scanner = (44, 51), (56, 63), (56, 70), (78, 90)
    return samples([[(44, 70), scanner], [picking, short], [picking, long],
                    [picking, long, scanner], [picking, short]], text, idx=55)


def test_packing_orders_breaks_v3_tie_and_preserves_retrieval_contract():
    records = packing_case()
    row, audit, uncertainty = resolve(records)
    assert row["status"] == "accepted" and row["spans"] == ["picking", "packing orders"]
    assert offsets(row) == [(44, 51), (56, 70)]
    details = row["accepted_span_details"]
    assert [s["accepted_by"] for s in details] == ["exact_vote", "weighted_cluster"]
    assert [s["exact_votes"] for s in details] == [4, 2]
    assert score_decision(row)["score"] == 3
    for rule in ("span_f1", "span_jaccard"):
        assert 0 < score_span_sets(row, uncertainty, rule)["score"] < 1
    labels = audit["exact_labels"]
    assert all(set(label) == {"label_id", "text", "start", "end", "sample_indexes", "exact_votes", "is_accepted"}
               for label in labels)
    assert [label["text"] for label in labels if label["is_accepted"]] == ["picking"]
    evidence = audit["weight_evidence"]
    assert list(evidence["weights"].values()) == pytest.approx(
        [0.102041, 0.219728, 0.227211, 0.231293, 0.219728], abs=1e-6)
    assert len(evidence["pairwise"]) == 10
    pair = next(p for p in evidence["pairwise"] if p["sample_indexes"] == [1, 2])
    assert pair["soft_span_f1"] == 0.75
    winner, noise = audit["families"]
    assert winner["margin"] == 0.019048
    assert winner["support"] == 4 and winner["winner_label_id"] == "span:55:56:70"
    assert [c["direct_support"] for c in winner["candidates"]] == [4, 4]
    assert noise["outcome"] == "audit_noise" and noise["support"] == 2
    assert aggregate_records(records, POLICY) == aggregate_records(records[::-1], POLICY)
    compact, *empty = resolve(records[::-1], include_audit=False)
    assert empty == [{}, {}] and compact["status"] == row["status"]
    assert offsets(compact) == offsets(row)


def test_lamar_long_variant_cannot_bridge_two_protected_skills():
    text = "掌握数据分析和数据可视化，熟悉项目管理，具备沟通能力。"
    a, b, c, d = (2, 6), (7, 12), (15, 19), (22, 26)
    data = samples([[(2, 12), c, d], [a, b, c], [a, c, d], [a, b, c, d],
                    [b, (20, 26)]], text)
    row, audit, _ = resolve(data)
    assert row["spans"] == ["数据分析", "数据可视化", "项目管理", "沟通能力"]
    assert audit["explained_variants"][0]["explained_by_label_ids"] == [
        "span:1:2:6", "span:1:7:12"]
    assert not audit["families"]


def test_all_existence_gates_are_unchanged_and_never_weight_early_exits():
    for valid in range(6):
        for positives in range(valid + 1):
            data = samples([[(0, 1)]] * positives + [[]] * (valid - positives)
                           + [None] * (5 - valid))
            row, audit, _ = resolve(data)
            assert row["existence_consensus"]["valid_votes"] == valid
            assert not audit["weighting_applied"]


def test_valid_empty_votes_count_towards_q_and_original_indexes_survive_failures():
    data = samples([None, [(0, 2)], [], None, [(0, 2)]])
    row, audit, uncertainty = resolve(data)
    assert row["existence_consensus"]["required_support"] == 2
    assert not audit["weighting_applied"]
    assert uncertainty["valid_sample_indexes"] == [1, 2, 4]
    assert uncertainty["sample_label_ids"]["2"] == []
    assert score_span_sets(row, uncertainty, "span_f1")["score"] == pytest.approx(2 / 3)
    row, audit, _ = resolve(samples([[(0, 2)], [(0, 2)], [(5, 7)], [], []]))
    assert row["status"] == "unsolved"
    assert row["existence_consensus"]["required_support"] == 3
    assert "weighted_support" not in audit["families"][0]
    assert all(f["outcome"] == "audit_noise" for f in audit["families"])


def test_matching_is_one_to_one_stable_and_includes_threshold_equality():
    left = annotation("x" * 12, (0, 10))["spans"]
    right = annotation("x" * 12, (0, 1), (5, 6))["spans"]
    matches = match_spans(left, right[::-1], 0.1)
    assert matches == [((0, 10), (0, 1), Fraction(1, 10))]
    assert soft_span_f1(left, right, matches) == Fraction(1, 15)
    assert not match_spans(left, right, 0.101)
    positive = {3: left, 1: right, 4: left}
    weights, audit = compute_sample_weights(positive, 0.1)
    assert sum(weights.values()) == 1 and min(weights.values()) >= 0
    assert [tuple(p["sample_indexes"]) for p in audit["pairwise"]] == list(combinations([1, 3, 4], 2))
    assert weights[3] == weights[4] > weights[1]
    assert compute_sample_weights(positive, 0.1, include_audit=False) == (weights, {})


def test_disjoint_answers_fall_back_to_uniform_without_publishing():
    row, audit, _ = resolve(samples([[(i, i + 1)] for i in range(5)]))
    assert row["status"] == "unsolved" and not row["spans"]
    assert audit["weighting_skip_reason"] == "noise_only"


@pytest.mark.parametrize("ranges, reason", [
    ([[(0, 4)], [(0, 4)], [(0, 10)], [(0, 10)], []], "family_boundary_tie"),
    ([[(0, 4), (6, 10)]] * 2 + [[(0, 10)]] * 2 + [[]], "family_split_merge_conflict"),
    ([[(i, i + 10)] for i in range(0, 35, 7)], "family_boundary_tie"),
])
def test_unresolved_family_blocks_partial_results(ranges, reason):
    data = samples([coords + [(80, 81)] if coords else [] for coords in ranges])
    row, audit, _ = resolve(data)
    assert row["status"] == "unsolved" and row["has_skill"] is None
    assert not row["accepted_span_details"] and not row["spans"]
    assert reason in row["reasons"] and not select_annotations([row])[0]
    assert resolve(data, include_audit=False)[0]["status"] == "unsolved"
    family, = audit["families"]
    assert family["reason"] == reason
    assert ("weighted_support" in family) == (reason == "family_boundary_tie")
    if reason == "family_split_merge_conflict":
        assert family["support"] == 4 and family["conflict_sample_indexes"] == [0, 1]
    if reason == "family_boundary_tie":
        assert family["margin"] == 0 and all(c["eligible"] for c in family["candidates"])


def test_exact_repeated_text_and_touching_offsets():
    row, _, _ = resolve(samples([[(0, 3), (3, 6)]] * 5, "SQLSQL"))
    assert row["spans"] == ["SQL", "SQL"] and offsets(row) == [(0, 3), (3, 6)]


def test_overlapping_winners_in_distinct_iou_clusters_block_publication():
    data = samples([
        [(0, 10), (10, 19)], [(0, 10), (10, 18)],
        [(0, 9), (9, 19)], [(1, 9), (9, 19)], [(0, 8), (11, 19)],
    ])
    row, audit, _ = resolve(data)
    assert row["status"] == "unsolved" and row["reasons"] == ["accepted_span_conflict"]
    assert audit["accepted_span_conflicts"] == [["span:1:0:10", "span:1:9:19"]]
    assert not offsets(row) and not offsets(resolve(data, include_audit=False)[0])


def test_exact_support_threshold_and_zero_weight_boundary():
    def fixed(positive, pair_iou, *, include_audit):
        return {i: Fraction(w, 100) for i, w in enumerate([17, 17, 0, 33, 33])}, {}

    data = samples([[(0, 4)], [(0, 4)], [(0, 10)], [(20, 21)], [(20, 21)]])
    with patch("common.consensus.aggregation.compute_sample_weights", fixed):
        row, audit, _ = resolve(data)
    region = audit["families"][0]
    assert region["weighted_support"] == .34 and region["outcome"] == "accepted"
    assert region["candidates"][0]["direct_weight"] == .34
    assert region["candidates"][1]["exclusion_reason"] == "zero_exact_weight"
    assert offsets(row) == [(0, 4)]
