from dataclasses import replace
from fractions import Fraction as Q
from unittest.mock import Mock, patch

import pytest
from common.consensus import aggregation, boundaries, sample_weighting
from common.consensus.sample_weighting import compute_sample_weights, match_spans
from tests.common.test_consensus import CFG, samples, vote
from tests.common.consensus_cases import CASES, SENTENCE, prediction


TWO_FAMILIES = [[(0, 5), (12, 17)], [(0, 4), (12, 16)], [(0, 4)], [(12, 16)], []]
MIXED = [[(0, 2), (3, 5), (10, 14), (20, 21)], [(0, 5), (11, 15)], [(0, 4), (12, 16)], [], []]
NEAR_TIE = [[(0, 2)], [(0, 5)], [(0, 5)], [(8, 9)], [(8, 9)]]
BRIDGE = [[(0, 1), (10, 11)]] * 3 + [[(0, 11)]] * 2


@pytest.mark.parametrize("idx,answers,calls", [
    *((idx, case.answers, case.calls) for idx, case in CASES.items()),
    (1001, TWO_FAMILIES, 1), (1002, MIXED, 1), (1003, BRIDGE, 0),
    (1004, [[(0, 4)], [(1, 5)], [(2, 6)], [], []], 1),
    (1005, NEAR_TIE, 1), (1006, NEAR_TIE, 1),
])
def test_audit_switch_preserves_decisions_without_formatting(monkeypatch, idx, answers, calls):
    displayed = Mock(wraps=sample_weighting.displayed)
    for module in (aggregation, boundaries, sample_weighting):
        monkeypatch.setattr(module, "displayed", displayed)
    weights = Mock(wraps=compute_sample_weights)
    monkeypatch.setattr(aggregation, "compute_sample_weights", weights)
    config = CFG["aggregation"].copy()
    if idx == 1004:
        # Cluster overlapping boundaries, but admit only identical pairs for agreement.
        config["pair_iou"] = 1
    if idx in (1005, 1006):
        diff = Q(0) if idx == 1005 else Q(1, 10**9)
        weights.return_value = ({0: Q(17, 100) + diff, 1: Q(1, 10), 2: Q(7, 100),
                                 3: Q(33, 100), 4: Q(33, 100) - diff}, {})
    args = {"idx": idx, "sentence": SENTENCE, "samples": samples(answers),
            "total_samples": len(answers), "config": config}
    full = aggregation.aggregate_consensus(**args, include_audit=True)
    assert weights.call_count == calls and bool(displayed.call_count) == bool(calls)
    for label in full.audit["exact_labels"]:
        assert set(label) == {"label_id", "text", "start", "end", "sample_indexes", "exact_votes", "is_accepted"}
        assert label["is_accepted"] is (label["exact_votes"] >= full.existence_consensus["required_support"])
    if idx == 1004:
        assert full.audit["weight_evidence"]["fallback_reason"] == "zero_agreement"
    if idx in (1005, 1006):
        family = full.audit["families"][0]
        assert family["weighted_support"] == .34 and family["margin"] == 0
        assert full.status == ("unsolved" if idx == 1005 else "accepted")

    weights.reset_mock()
    displayed.reset_mock()
    compact = aggregation.aggregate_consensus(**args, include_audit=False)
    assert compact == replace(full, audit={}, uncertainty={})
    assert weights.call_count == calls
    displayed.assert_not_called()


def test_pair_threshold_is_inclusive():
    spans = prediction([(0, 1)])["spans"]
    assert match_spans(spans, prediction([(0, 10)])["spans"], .1)


def test_covered_label_stops_at_first_locked_overlap():
    with patch.object(aggregation, "positive_overlap", wraps=aggregation.positive_overlap) as overlap:
        result = vote(samples(BRIDGE), audit=False)
    assert result.status == "accepted"
    assert sum(call.args[1]["end"] == 11 and call.args[1]["start"] == 0 for call in overlap.call_args_list) == 1


def test_only_family_needs_enough_votes_and_weight_in_a_chain():
    # Adjacent intervals overlap by 3/17. The left endpoint has only two neighbors
    # including itself, with combined weight .30, but leads on exact weight.
    answers = [[(i, i + 10)] for i in range(0, 35, 7)]
    weights = {i: Q(w, 100) for i, w in enumerate([25, 5, 24, 23, 23])}
    with patch.object(aggregation, "compute_sample_weights", return_value=(weights, {})):
        result = vote(samples(answers))
        compact = vote(samples(answers), audit=False)
    assert result.status == compact.status == "accepted"
    assert result.accepted_span_details == compact.accepted_span_details
    family, = result.audit["families"]
    assert family["support"] == 5 and family["weighted_support"] == 1
    candidate = family["candidates"][0]
    assert candidate["direct_support"] == 2 and candidate["direct_weight"] == .30
    assert candidate["eligible"] and candidate["exact_weight"] == .25
    assert family["winner_label_id"] == candidate["label_id"] == "span:1:0:10"


def test_low_family_weight_still_blocks_a_unique_winner():
    answers = [[(0, 10)], [(0, 10)], [(0, 1)], [(20, 21)], [(20, 21)]]
    weights = {i: Q(w, 100) for i, w in enumerate([11, 11, 11, 33, 34])}
    with patch.object(aggregation, "compute_sample_weights", return_value=(weights, {})):
        result = vote(samples(answers))
    assert result.status == "unsolved"
    family = result.audit["families"][0]
    assert family["support"] == 3 and family["weighted_support"] == .33
    assert family["reason"] == "family_insufficient_weighted_support"


def test_two_families_one_pass_and_full_answers():
    answers = TWO_FAMILIES
    with patch.object(aggregation, "compute_sample_weights", wraps=compute_sample_weights) as spy:
        r = vote(samples(answers))
        assert spy.call_count == 1 and len(r.accepted_span_details) == 2
        assert len(r.audit["weight_evidence"]["pairwise"]) == 6


def test_zero_agreement():
    weights, evidence = compute_sample_weights(
        {i: prediction([(i, i+1)])["spans"] for i in range(3)}, .1)
    assert set(weights.values()) == {Q(1, 3)}
    assert evidence["fallback_reason"] == "zero_agreement"


def test_t31_mixed_conflict_noise_and_resolvable_cluster():
    answers = MIXED
    with patch.object(aggregation, "compute_sample_weights", wraps=compute_sample_weights) as spy:
        result = vote(samples(answers))
    assert spy.call_count == 1
    assert result.status == "unsolved" and result.accepted_span_details == []
    assert result.reasons == ["family_split_merge_conflict"]
    conflict, resolved, noise = result.audit["families"]
    assert conflict["conflict_sample_indexes"] == [0] and noise["outcome"] == "audit_noise"
    assert resolved["winner_label_id"] == "span:1:11:15"
    assert resolved["candidates"][1]["direct_sample_indexes"] == [0, 1, 2]
