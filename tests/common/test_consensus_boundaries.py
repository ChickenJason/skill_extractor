from fractions import Fraction as Q
from unittest.mock import patch

from common.consensus import aggregation
from common.consensus.sample_weighting import compute_sample_weights, match_spans
from tests.common.test_consensus import samples, vote
from tests.common.consensus_cases import prediction


def test_exact_thresholds_and_unrounded_tie():
    spans = prediction([(0, 1)])["spans"]
    assert match_spans(spans, prediction([(0, 10)])["spans"], .1)
    answers = [[(0, 2)], [(0, 5)], [(0, 5)], [(8, 9)], [(8, 9)]]
    for diff, expected in [(0, "unsolved"), (Q(1, 10**9), "accepted")]:
        weights = {0: Q(17, 100)+diff, 1: Q(1, 10), 2: Q(7, 100),
                   3: Q(33, 100), 4: Q(33, 100)-diff}
        with patch.object(aggregation, "compute_sample_weights", return_value=(weights, {})):
            result = vote(samples(answers))
        assert result.status == expected
        family = result.audit["families"][0]
        assert family["weighted_support"] == .34 and family["margin"] == 0


def test_two_families_one_pass_and_full_answers():
    answers = [[(0, 5), (12, 17)], [(0, 4), (12, 16)], [(0, 4)], [(12, 16)], []]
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
    answers = [[(0, 2), (3, 5), (10, 14), (20, 21)], [(0, 5), (11, 15)],
               [(0, 4), (12, 16)], [], []]
    with patch.object(aggregation, "compute_sample_weights", wraps=compute_sample_weights) as spy:
        result = vote(samples(answers))
    assert spy.call_count == 1
    assert result.status == "unsolved" and result.accepted_span_details == []
    assert result.reasons == ["family_split_merge_conflict"]
    conflict, resolved, noise = result.audit["families"]
    assert conflict["conflict_sample_indexes"] == [0] and noise["outcome"] == "audit_noise"
    assert resolved["winner_label_id"] == "span:1:11:15"
    assert resolved["candidates"][1]["direct_sample_indexes"] == [0, 1, 2]
