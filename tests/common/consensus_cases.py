"""Synthetic regression examples. Offsets follow the design, no experiment files needed."""

from dataclasses import dataclass

SENTENCE = "0123456789" * 48


def prediction(intervals, sentence=SENTENCE):
    return {"has_skill": bool(intervals), "spans": [
        {"text": sentence[a:b], "start": a, "end": b} for a, b in intervals
    ]}


@dataclass(frozen=True)
class Case:
    answers: list
    status: str
    calls: int
    reason: str
    winner: tuple | None = None


base306 = [(47, 64), (163, 169), (185, 191), (346, 395), (396, 436)]
long202 = [(0, 16), (17, 28), (33, 41)]
long282 = [(57, 102), (114, 137), (148, 168)]
long42 = [(2, 46), (63, 101)]
conflict = [[(0, 1), (2, 4), (5, 7)], [(0, 1), (2, 7)], [(0, 1), (2, 6)], [], []]
weak_majority = [[(0, 1)] + [(j, j+1) for j in range(i, i+6)]
                 for i in (2, 8, 14)] + [[(21, 22)], [(21, 22)]]
CASES = {
    42: Case([long42, long42, [(63, 85)], [(63, 85)], []],
             "unsolved", 1, "family_boundary_tie"),
    55: Case([[(44, 70), (78, 90)], [(44, 51), (56, 63)], [(44, 51), (56, 70)],
              [(44, 51), (56, 70), (78, 90)], [(44, 51), (56, 63)]],
             "accepted", 1, "all_span_families_resolved", (56, 70)),
    202: Case([long202, [(0, 41)], [(10, 16), (17, 28), (33, 41)], long202, [(0, 41)]],
              "unsolved", 0, "family_insufficient_overlap_votes"),
    282: Case([long282, [], [(57, 102), (123, 131), (156, 168)], [], long282],
              "unsolved", 1, "family_insufficient_overlap_votes", (148, 168)),
    306: Case([base306 + extra for extra in [
        [(98, 148), (207, 291)], [(98, 148), (207, 243)], [(98, 148), (207, 291)],
        [(98, 148)], [(98, 118), (119, 148), (207, 243)],
    ]], "accepted", 1, "all_span_families_resolved", (207, 291)),
    901: Case(weak_majority, "accepted", 0, "all_span_families_resolved", (0, 1)),
    902: Case(conflict, "unsolved", 0, "family_split_merge_conflict"),
    903: Case([None] * 5, "abstained", 0, "insufficient_valid_samples"),
    904: Case([[(0, 4)], [(1, 5)], [(2, 6)], [], []],
              "accepted", 1, "all_span_families_resolved", (1, 5)),
}


def internal_failure(*args, **kwargs):
    raise AssertionError("internal sampling failure")
