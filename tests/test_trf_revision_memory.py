"""Deterministic, position-based TRF revision history."""

import pytest

from trf_interaction.revision_memory import (
    annotation_snapshot, build_revision_memory, classify_changes, compare_annotations,
)


def snapshot(sentence, n, positions):
    spans = [{"start": a, "end": b, "text": sentence[a:b]} for a, b in positions]
    return annotation_snapshot(n, sentence, {"has_skill": bool(spans), "spans": spans})


def memory(sentence, *positions):
    return build_revision_memory(sentence, [
        snapshot(sentence, n, spans) for n, spans in enumerate(positions)])


@pytest.mark.parametrize("old,new,kind", [
    ([], [(0, 2)], "add"),
    ([(1, 2)], [], "remove"),
    ([(1, 2)], [(0, 2)], "expand"),
    ([(0, 4)], [(1, 3)], "shrink"),
    ([(0, 2), (3, 5)], [(0, 5)], "merge"),
    ([(0, 5)], [(0, 2), (3, 5)], "split"),
    ([(0, 2)], [(1, 4)], "replace"),
    ([(0, 2), (2, 4)], [(1, 3), (3, 5)], "replace"),
])
def test_components_and_offline_classification(old, new, kind):
    sentence = "abcdef"
    pair = [snapshot(sentence, 0, old), snapshot(sentence, 1, new)]
    components = compare_annotations(*pair)
    assert classify_changes(components, 1) == [kind]
    assert memory(sentence, old[::-1], new[::-1]) == [{
        "round": 1, "before": [sentence[a:b] for a, b in old],
        "after": [sentence[a:b] for a, b in new],
    }]


def test_touching_changes_and_equal_text_are_not_coalesced():
    assert memory("SQLSQL", [(0, 3)], [(3, 6)]) == [
        {"round": 1, "before": ["SQL"], "after": [], "region": [0, 3]},
        {"round": 1, "before": [], "after": ["SQL"], "region": [3, 6]},
    ]
    for previous in [(0, 3), (4, 7)]:
        assert memory("SQL SQL", [previous], [(0, 7)]) == [
            {"round": 1, "before": ["SQL"], "after": ["SQL SQL"], "region": [0, 7],
             "before_offsets": [list(previous)], "after_offsets": [[0, 7]]}]
    # The repeated fragment overlaps itself and the absolute region starts after an emoji.
    assert memory("😀aaa", [(2, 4)], [(1, 4)])[0]["before_offsets"] == [[2, 4]]


def test_return_is_local_and_expires_by_round_not_by_edits():
    first = [(0, 1), (2, 3)]
    joined = [(0, 3)]
    latest = first + [(4, 5)]
    assert memory("a b c", first, joined, latest) == [
        {"round": 2, "before": ["a b"], "after": ["a", "b"], "returned_to_round": 0},
        {"round": 2, "before": [], "after": ["c"]},
    ]
    assert memory("a b c", first, [], []) == memory("a b c", first, [])
    assert memory("a b c", first, [], [], []) == []
    assert memory("a b c", first, [], joined, []) == [
        {"round": 3, "before": ["a b"], "after": [], "returned_to_round": 1}]
    assert memory("a b c", first, first, first) == []


def test_non_return_keeps_both_deltas_newest_first():
    assert memory("abcdef", [(0, 2)], [(1, 4)], [(0, 3)]) == [
        {"round": 2, "before": ["bcd"], "after": ["abc"]},
        {"round": 1, "before": ["ab"], "after": ["bcd"]},
    ]


def test_reject_invalid_annotations_and_nonconsecutive_window():
    with pytest.raises(ValueError):
        snapshot("abcd", 0, [(0, 2), (1, 3)])
    with pytest.raises(ValueError):
        annotation_snapshot(0, "xyz", {"has_skill": True,
                                       "spans": [{"start": 0, "end": 1, "text": "y"}]})
    with pytest.raises(ValueError):
        build_revision_memory("a", [snapshot("a", 1, []), snapshot("a", 3, [])])
