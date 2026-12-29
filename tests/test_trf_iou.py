"""Self-annotation and both inference branches share the same boundary decisions."""

from fractions import Fraction

import pytest

from tests.test_trf_consensus_voting import prediction, samples, consensus_for, projected_prediction
from common.consensus.intervals import span_iou


@pytest.mark.parametrize("left,right,expected", [
    ((4, 20), (4, 20), Fraction(16, 16)),
    ((4, 20), (12, 20), Fraction(8, 16)),
    ((0, 6), (2, 8), Fraction(4, 8)),
    ((0, 3), (3, 7), Fraction(0, 7)),
    ((0, 3), (9, 13), Fraction(0, 7)),
])
def test_iou_is_symmetric_and_union_excludes_uncovered_gaps(left, right, expected):
    a, b = (dict(zip(("start", "end"), pair)) for pair in (left, right))
    assert span_iou(a, b) == span_iou(b, a) == expected


def test_iou_counts_positions_including_repeated_and_unicode_characters():
    sentence = "机机😀aa"
    assert span_iou(
        {"start": 0, "end": len(sentence), "text": sentence},
        {"start": 2, "end": 5, "text": sentence[2:]},
    ) == Fraction(3, 5)


@pytest.mark.parametrize("bad", [(1, 1), (2, 1)])
def test_iou_rejects_empty_or_reversed_intervals(bad):
    with pytest.raises(ValueError):
        span_iou({"start": bad[0], "end": bad[1]}, {"start": 0, "end": 3})


def audited(sentence, values):
    result = consensus_for(sentence, values, audit=True)
    return result, result["audit"]


def test_a_single_middle_vote_does_not_beat_more_frequent_boundaries():
    sentence = "Contribute to insights communication to stakeholders"
    wide = prediction(sentence, sentence)
    middle = prediction(sentence, "insights communication to stakeholders")
    short = prediction(sentence, "insights communication")
    values = [wide, short, short, wide, middle]
    for ordered in (values, values[::-1]):
        decision, audit = audited(sentence, ordered)
        family = audit["families"][0]
        assert all(c["direct_support"] == 5 for c in family["candidates"])
        assert decision["status"] == "accepted"
        assert projected_prediction(samples(*ordered), 5, sentence=sentence) == wide


def test_family_threshold_uses_valid_count_and_sparse_indexes():
    sentence = "project planning"
    wide, narrow = prediction(sentence, sentence), prediction(sentence, "planning")
    values = [None, None, None, None, wide, narrow, prediction(sentence)]
    decision, audit = audited(sentence, values)
    family = audit["families"][0]
    assert family["support"] == 2 and family["sample_indexes"] == [4, 5]
    assert decision["existence_consensus"]["required_support"] == 2
    assert family["reason"] == "family_boundary_tie" and decision["status"] == "unsolved"
    assert projected_prediction(samples(*values), 7, sentence=sentence) == wide


def test_split_merge_conflict_only_for_supported_families():
    sentence = "alpha beta gamma SQL"
    split, full = prediction(sentence, "alpha", "gamma"), prediction(sentence, "alpha beta gamma")
    sql, empty = prediction(sentence, "SQL"), prediction(sentence)
    values = [split, full, sql, empty, empty]
    decision, audit = audited(sentence, values)
    family = next(f for f in audit["families"] if len(f["members"]) == 3)
    assert family["support"] == 2 and family["sample_indexes"] == [0, 1]
    assert family["outcome"] == "audit_noise" and not family["candidates"]
    assert decision["status"] == "unsolved"
    values[2] = split
    decision, audit = audited(sentence, values)
    assert audit["families"][0]["reason"] == "family_split_merge_conflict"
    assert consensus_for(sentence, values)["status"] == decision["status"] == "unsolved"
    assert projected_prediction(samples(*values), 5, sentence=sentence) == split


def test_overlap_chain_uses_weighted_consensus():
    sentence = "alpha beta gamma delta"
    modal = prediction(sentence, "alpha beta")
    values = [modal, modal, prediction(sentence, "beta gamma"), prediction(sentence, "gamma delta"),
              prediction(sentence)]
    decision, audit = audited(sentence, values)
    assert audit["families"][0]["winner_label_id"] == "span:17:0:10"
    assert consensus_for(sentence, values)["status"] == decision["status"] == "accepted"
    assert decision["accepted_span_details"][0]["accepted_by"] == "weighted_cluster"
    assert projected_prediction(samples(*values), 5, sentence=sentence) == modal


def test_cluster_accepts_exact_iou_threshold():
    sentence = "abcdefghij SQL"
    broad = prediction(sentence, "abcdefghij")
    values = [broad, broad, prediction(sentence, "a", "SQL"), prediction(sentence, "SQL"),
              prediction(sentence, "SQL")]
    decision, audit = audited(sentence, values)
    assert audit["families"][0]["outcome"] == decision["status"] == "accepted"
    assert projected_prediction(samples(*values), 5, sentence=sentence) == prediction(sentence, "abcdefghij", "SQL")
