"""Self-annotation and both inference branches share the same boundary decisions."""

import pytest

from tests.test_trf_consensus_voting import prediction, samples, consensus_for
from tests.self_annotator.test_hard_span_matcher import CONFIG
from self_annotator.hard_span_matcher import character_iou
from self_annotator.consensus import aggregate_sentence
from trf_interaction.voting import vote_samples, voting_configuration


@pytest.mark.parametrize("left,right,expected", [
    ((4, 20), (4, 20), (16, 16, 1.0)),
    ((4, 20), (12, 20), (8, 16, 0.5)),
    ((0, 6), (2, 8), (4, 8, 0.5)),
    ((0, 3), (3, 7), (0, 7, 0.0)),
    ((0, 3), (9, 13), (0, 7, 0.0)),
])
def test_iou_is_symmetric_and_union_excludes_uncovered_gaps(left, right, expected):
    a, b = (dict(zip(("start", "end"), pair)) for pair in (left, right))
    assert character_iou(a, b) == character_iou(b, a) == expected


def test_iou_counts_positions_including_repeated_and_unicode_characters():
    sentence = "机机😀aa"
    assert character_iou({"start": 0, "end": len(sentence), "text": sentence},
                         {"start": 2, "end": 5, "text": sentence[2:]}) == (3, 5, 0.6)


@pytest.mark.parametrize("bad", [(1, 1), (2, 1)])
def test_iou_rejects_empty_or_reversed_intervals(bad):
    with pytest.raises(ValueError):
        character_iou({"start": bad[0], "end": bad[1]}, {"start": 0, "end": 3})


def audited(sentence, values, threshold=0.4):
    records = [
        {"sample_index": i, "parse_status": "ok", "annotation": {
            "has_skill": int(p["has_skill"]), "spans": p["spans"],
        }} if p else {"sample_index": i, "parse_status": "failed"}
        for i, p in enumerate(values)
    ]
    config = voting_configuration(len(values), threshold)["aggregation"]
    return aggregate_sentence(1, sentence, records, config, total_samples=len(values))[:2]


def test_symmetric_iou_can_choose_a_less_frequent_middle_boundary():
    sentence = "Contribute to insights communication to stakeholders"
    wide = prediction(sentence, sentence)
    middle = prediction(sentence, "insights communication to stakeholders")
    short = prediction(sentence, "insights communication")
    values = [wide, short, short, wide, middle]
    assert CONFIG == voting_configuration(5)["aggregation"]["hard_match"]
    for ordered in (values, values[::-1]):
        decision, audit = audited(sentence, ordered)
        assert decision["spans"] == ["insights communication to stakeholders"]
        assert audit["families"][0]["hard_match"]["candidate_rankings"][0]["overlap_votes"] == 5
        assert vote_samples(samples(*ordered), 5, sentence=sentence) == middle


def test_family_threshold_uses_valid_count_and_sparse_indexes():
    sentence = "project planning"
    wide, narrow = prediction(sentence, sentence), prediction(sentence, "planning")
    values = [None, None, None, None, wide, narrow, prediction(sentence)]
    decision, audit = audited(sentence, values)
    family = audit["families"][0]
    assert family["support"] == 2 and family["sample_indexes"] == [4, 5]
    assert family["hard_match"]["required_overlap_votes"] == 2
    assert family["reason"] == "family_boundary_tie" and decision["status"] == "unsolved"
    assert vote_samples(samples(*values), 7, sentence=sentence) == wide


def test_split_merge_conflict_only_for_supported_families():
    sentence = "alpha beta gamma SQL"
    split, full = prediction(sentence, "alpha", "gamma"), prediction(sentence, "alpha beta gamma")
    sql, empty = prediction(sentence, "SQL"), prediction(sentence)
    values = [split, full, sql, empty, empty]
    decision, audit = audited(sentence, values)
    family = next(f for f in audit["families"] if len(f["members"]) == 3)
    assert family["support"] == 2 and family["sample_indexes"] == [0, 1]
    assert family["outcome"] == "audit_noise" and family["hard_match"] is None
    assert decision["status"] == "unsolved"
    values[2] = split
    decision, audit = audited(sentence, values)
    assert audit["families"][0]["reason"] == "family_split_merge_conflict"
    assert consensus_for(sentence, values)["status"] == decision["status"] == "unsolved"
    assert vote_samples(samples(*values), 5, sentence=sentence) == split


def test_overlap_chain_fails_and_falls_back_to_most_frequent_answer():
    sentence = "alpha beta gamma delta"
    modal = prediction(sentence, "alpha beta")
    values = [modal, modal, prediction(sentence, "beta gamma"), prediction(sentence, "gamma delta"),
              prediction(sentence)]
    decision, audit = audited(sentence, values)
    assert audit["families"][0]["reason"] == "family_insufficient_overlap_votes"
    assert consensus_for(sentence, values)["status"] == decision["status"] == "unsolved"
    assert vote_samples(samples(*values), 5, sentence=sentence) == modal


@pytest.mark.parametrize("threshold,accepted", [(0.4, True), (0.400001, False), (1, False)])
def test_custom_threshold_changes_consensus_but_keeps_complete_answer_fallback(threshold, accepted):
    sentence = "abcde SQL"
    broad = prediction(sentence, "abcde")
    values = [broad, broad, prediction(sentence, "ab", "SQL"), prediction(sentence, "SQL"),
              prediction(sentence, "SQL")]
    decision, audit = audited(sentence, values, threshold)
    assert audit["families"][0]["hard_match"]["accepted"] is accepted
    assert decision["status"] == ("accepted" if accepted else "unsolved")
    # SQL alone and abcde alone each have two votes. SQL has higher mean set Jaccard.
    expected = prediction(sentence, "abcde", "SQL") if accepted else prediction(sentence, "SQL")
    assert vote_samples(samples(*values), 5, sentence=sentence,
                        configuration=voting_configuration(5, threshold)) == expected
