"""TRF-only boundary policy: symmetric character IoU and deterministic family choice."""

import pytest

from tests.test_trf_consensus_voting import prediction, samples, consensus_for
from tests.self_annotator.test_hard_span_matcher import member, CONFIG
from self_annotator.hard_span_matcher import character_iou, hard_match_family
from self_annotator.consensus import aggregate_sentence
from trf_interaction.voting import vote_samples, voting_configuration


def match(members, threshold=0.5, total=5, **kwargs):
    indexes = sorted({i for m in members for i in m["sample_indexes"]})
    return hard_match_family(
        members, sample_indexes=indexes, valid_sample_count=len(indexes),
        exact_accept_votes=(total + 1) // 2, min_family_support=(total + 1) // 2,
        total_samples=total, config=voting_configuration(total, threshold)["aggregation"]["hard_match"],
        **kwargs)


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


def test_exact_votes_precede_iou_and_rejected_winner_is_not_replaced():
    members = [member("modal", "a" * 10, 0, 10, [0, 1]),
               member("middle", "b" * 8, 1, 9, [2]),
               member("small", "c" * 6, 2, 8, [3])]
    result = match(members, threshold=0.7)
    assert result["proposed_winner_label_id"] == "modal"
    assert result["minimum_iou"] == 0.6 and not result["accepted"]
    assert next(m for m in result["candidate_rankings"] if m["label_id"] == "middle")["minimum_iou"] == 0.75
    assert result["winner_label_id"] is None  # No second attempt with the eligible middle boundary.


def test_minimum_iou_precedes_sample_order():
    members = [member("wide", "x" * 10, 0, 10, [0]),
               member("narrow", "x" * 6, 2, 8, [1]),
               member("middle", "x" * 8, 1, 9, [2])]
    result = match(members)
    assert result["accepted"] and result["winner_label_id"] == "middle"
    assert result["minimum_iou"] == 0.75


def test_average_iou_breaks_minimum_tie_without_vote_weighting():
    members = [member("early", "x" * 10, 1, 11, [0, 1]),
               member("best", "x" * 10, 0, 10, [2, 3]),
               member("small", "x" * 5, 3, 8, [4]),
               member("near_best", "x" * 9, 0, 9, [5])]
    result = match(members, total=7)
    assert result["winner_label_id"] == "best" and result["minimum_iou"] == 0.5
    assert result["average_iou"] == pytest.approx((9/11 + 0.5 + 0.9) / 3, abs=1e-6)
    # Changing the number of supporters of another boundary does not weight its IoU.
    members[-1]["sample_indexes"].append(6)
    members[-1]["exact_votes"] = 2
    changed = match(members, total=7)
    best = next(row for row in changed["candidate_rankings"] if row["label_id"] == "best")
    assert best["average_iou"] == result["average_iou"]


@pytest.mark.parametrize("first", ["wide", "narrow"])
def test_equal_iou_uses_earliest_support_not_length(first):
    members = [member("wide", "project planning", 0, 16, [0, 1] if first == "wide" else [2, 3]),
               member("narrow", "planning", 8, 16, [0, 1] if first == "narrow" else [2, 3])]
    result = match(list(reversed(members)))
    assert result["accepted"] and result["winner_label_id"] == first
    assert result["minimum_iou"] == result["average_iou"] == result["required_threshold"] == 0.5
    assert match(members, include_audit=False, validated=True) == {
        k: result[k] for k in ("accepted", "reason", "winner_label_id")}


def test_identical_support_order_uses_start_end_as_last_tiebreak():
    members = [member("right", "x" * 10, 1, 11, [0, 1]),
               member("left", "x" * 10, 0, 10, [0, 1]),
               member("outer", "x" * 11, 0, 11, [2])]
    assert match(members)["winner_label_id"] == "left"


@pytest.mark.parametrize("threshold,accepted", [(0.5, True), (0.5 + 5e-13, True),
                                                (0.5 + 1e-9, False), (0.6, False)])
def test_fixed_threshold_keeps_float_tolerance(threshold, accepted):
    members = [member("wide", "project planning", 0, 16, [0, 1]),
               member("narrow", "planning", 8, 16, [2, 3])]
    assert match(members, threshold)["accepted"] is accepted


def test_overlap_chain_fails_on_zero_iou_and_keeps_full_answer_fallback():
    sentence = "alpha beta gamma delta"
    members = [member("modal", "alpha beta", 0, 10, [0, 1]),
               member("bridge", "beta gamma", 6, 16, [2]),
               member("tail", "gamma delta", 11, 22, [3])]
    result = match(members)
    assert result["minimum_iou"] == 0 and result["reason"] == "family_iou_overlap_failed"
    modal = prediction(sentence, "alpha beta")
    values = [modal, modal, prediction(sentence, "beta gamma"), prediction(sentence, "gamma delta"),
              {"has_skill": False, "spans": []}]
    assert consensus_for(sentence, values)["status"] == "unsolved"
    assert vote_samples(samples(*values), 5, sentence=sentence) == modal


def test_one_sample_cannot_inflate_family_support_with_two_disjoint_spans():
    sentence = "alpha beta gamma SQL"
    values = [prediction(sentence, "alpha", "gamma"), prediction(sentence, "alpha beta gamma"),
              prediction(sentence, "SQL")]
    adapted = [{"sample_index": i, "parse_status": "ok", "annotation": {
        "has_skill": 1, "spans": p["spans"]}} for i, p in enumerate(values)]
    consensus, audit, _ = aggregate_sentence(0, sentence, adapted, voting_configuration(5)["aggregation"])
    family = next(f for f in audit["families"] if len(f["members"]) == 3)
    assert family["support"] == 2 and family["sample_indexes"] == [0, 1]
    assert family["outcome"] == "audit_noise" and consensus["status"] == "unsolved"


def test_trf_policy_does_not_change_self_annotator_choice():
    members = [member("wide", "project planning", 0, 16, [0, 1]),
               member("narrow", "planning", 8, 16, [2, 3])]
    legacy = hard_match_family(members, sample_indexes=[0, 1, 2, 3], valid_sample_count=4,
                              exact_accept_votes=3, min_family_support=3, config=CONFIG)
    assert legacy["winner_label_id"] == "narrow"
    assert match(members)["winner_label_id"] == "wide"


def test_custom_iou_threshold_changes_family_acceptance_not_complete_answer_voting():
    sentence = "project planning SQL"
    wide, narrow = "project planning", "planning"
    values = [prediction(sentence, wide), prediction(sentence, narrow, "SQL"),
              prediction(sentence, wide, "SQL"), prediction(sentence, narrow), prediction(sentence, "SQL")]
    assert vote_samples(samples(*values), 5, sentence=sentence) == prediction(sentence, wide, "SQL")
    assert vote_samples(samples(*values), 5, sentence=sentence,
                        configuration=voting_configuration(5, 0.6)) == prediction(sentence, narrow, "SQL")
