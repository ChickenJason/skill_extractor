from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from self_annotator.config import load_config  # noqa: E402
from self_annotator.hard_span_matcher import character_iou, hard_match_family


CONFIG = load_config(PROJECT_ROOT / "config" / "self_annotator_qwen.json")["aggregation"]["hard_match"]


def member(label: str, text: str, start: int, end: int, indexes: list[int]) -> dict:
    return {
        "label_id": label,
        "text": text,
        "start": start,
        "end": end,
        "exact_votes": len(indexes),
        "sample_indexes": indexes,
    }


def match(members, *, valid=5, threshold=None, audit=True):
    indexes = sorted({i for m in members for i in m["sample_indexes"]})
    gate = 3 * valid / 5
    return hard_match_family(
        members, sample_indexes=indexes, valid_sample_count=valid,
        exact_accept_votes=gate, min_family_support=gate,
        config=CONFIG if threshold is None else {**CONFIG, "iou_threshold": threshold},
        include_audit=audit, validated=not audit,
    )


class HardSpanMatcherTests(unittest.TestCase):
    def test_iou_is_symmetric_and_threshold_inclusive(self):
        wide = member("wide", "abcde", 0, 5, [0, 1])
        short = member("short", "ab", 0, 2, [2])
        self.assertEqual(character_iou(wide, short), (2, 5, 0.4))
        self.assertEqual(character_iou(short, wide), (2, 5, 0.4))
        result = match([wide, short])
        self.assertEqual(result["winner_label_id"], "wide")
        self.assertEqual(result["iou_threshold"], 0.4)
        self.assertEqual(result["required_overlap_votes"], 3)
        self.assertEqual(result["candidate_rankings"][0], {
            "label_id": "wide", "overlap_votes": 3, "average_iou": 0.8, "exact_votes": 2, "eligible": True,
        })
        self.assertTrue(result["comparisons"][0]["passed"])
        failed = match([wide, short], threshold=0.41)
        self.assertEqual(failed["reason"], "family_insufficient_overlap_votes")
        self.assertIsNone(failed["winner_label_id"])
        self.assertFalse(any(row["eligible"] for row in failed["candidate_rankings"]))

    def test_overlap_votes_precede_mean_and_exact_votes(self):
        members = [
            member("most-frequent", "a", 0, 1, [0, 1]),
            member("middle", "ab", 0, 2, [2]),
            member("long", "abc", 0, 3, [3]),
        ]
        result = match(members)
        self.assertEqual(result["winner_label_id"], "middle")
        best, second, last = result["candidate_rankings"]
        self.assertEqual([best["overlap_votes"], second["overlap_votes"], last["overlap_votes"]], [4, 3, 2])
        self.assertLess(best["average_iou"], second["average_iou"])
        self.assertLess(best["exact_votes"], second["exact_votes"])
        self.assertAlmostEqual(second["average_iou"], (2 + 1/2 + 1/3) / 4, places=6)

    def test_mean_uses_samples_not_distinct_boundaries(self):
        members = [
            member("wide", "x" * 52, 0, 52, [1, 2]),
            member("short", "x" * 22, 14, 36, [0, 3]),
            member("middle", "x" * 38, 14, 52, [4]),
        ]
        result = match(members)
        self.assertEqual(result["winner_label_id"], "middle")
        self.assertEqual([r["overlap_votes"] for r in result["candidate_rankings"]], [5, 5, 5])
        self.assertAlmostEqual(result["candidate_rankings"][0]["average_iou"],
                               (1 + 2 * (38/52) + 2 * (22/38)) / 5, places=6)
        self.assertEqual(len(result["comparisons"]), 3)
        self.assertEqual(match(members[::-1], audit=False), {
            "accepted": True, "winner_label_id": "middle", "reason": "family_hard_match",
        })

    def test_exact_votes_break_equal_support_and_mean(self):
        result = match([
            member("a", "a", 0, 1, [0, 1]),
            member("ab", "ab", 0, 2, [2]),
            member("bcd", "bcd", 1, 4, [3, 4]),
        ])
        self.assertEqual(result["winner_label_id"], "a")
        first, second, _ = result["candidate_rankings"]
        for row in (first, second):
            self.assertEqual((row["overlap_votes"], row["average_iou"]), (3, 0.5))
        self.assertEqual((first["exact_votes"], second["exact_votes"]), (2, 1))

    def test_complete_tie_never_uses_length_position_or_sample_order(self):
        for start in (0, 1):
            members = [
                member("wide", "xxxy", 0, 4, [1, 2]),
                member("short", "xx", start, start + 2, [0, 3]),
            ]
            for order in (members, members[::-1]):
                result = match(order, valid=4)
                self.assertEqual(result["reason"], "family_boundary_tie")
                self.assertEqual(result["tied_label_ids"], ["short", "wide"])
                self.assertIsNone(result["winner_label_id"])
                self.assertEqual(match(order, valid=4, audit=False)["reason"], "family_boundary_tie")

    def test_split_merge_conflict_precedes_scoring(self):
        members = [
            member("left", "alpha", 0, 5, [0, 1]),
            member("right", "beta", 6, 10, [0, 1]),
            member("both", "alpha beta", 0, 10, [2]),
        ]
        result = match(members)
        self.assertEqual(result["reason"], "family_split_merge_conflict")
        self.assertEqual(result["conflicting_sample_indexes"], [0, 1])
        self.assertEqual(result["candidate_rankings"], [])
        self.assertEqual(match(members, audit=False)["reason"], "family_split_merge_conflict")

    def test_invalid_inputs_fail_closed(self):
        pair = [member("a", "x", 0, 1, [0]), member("b", "xx", 0, 2, [1])]
        self.assertEqual(match(pair, valid=2)["reason"], "hard_match_validation_failed")
        members = [member("a", "x", 0, 1, [0, 1]), member("b", "xx", 0, 2, [2])]
        for threshold in (True, 0, -1, 1.01, float("nan"), float("inf"), "0.4"):
            self.assertEqual(match(members, threshold=threshold)["reason"], "hard_match_validation_failed")
        self.assertEqual(match(members, valid=3)["reason"], "hard_match_validation_failed")
        members[0]["exact_votes"] = 1
        self.assertEqual(match(members)["reason"], "hard_match_validation_failed")


if __name__ == "__main__":
    unittest.main()
