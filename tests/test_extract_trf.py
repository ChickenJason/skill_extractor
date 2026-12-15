from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from tests.run_fixtures import header
from common.io_utils import sha256_file  # noqa: E402
from common.run_contract import RUN_SCHEMA
from extract_trf import (  # noqa: E402
    binary_mutual_information,
    extract_trfs,
    normalize_token,
    run,
    space_tokens,
    validate_decisions,
)


class ExtractTrfTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sentences = {
            1: "Skill skill, and code.",
            2: "Code review and SKILL",
            3: "skill? code code",
            4: "other, code",
            5: "unseen SKILL",
        }
        self.decisions = [
            {"idx": 1, "status": "accepted", "spans": [(0, 11)]},
            {"idx": 2, "status": "accepted", "spans": [(0, 11), (16, 21)]},
            {"idx": 3, "status": "negative", "spans": []},
            {"idx": 4, "status": "negative", "spans": []},
            {"idx": 5, "status": "unsolved", "spans": []},
        ]

    def test_space_offsets_and_edge_punctuation(self) -> None:
        self.assertEqual(space_tokens("a  SKILL?"), [("a", 0, 1), ("SKILL?", 3, 9)])
        self.assertEqual(normalize_token("(SKILL?),"), "skill")
        self.assertEqual(normalize_token("co-operate"), "co-operate")
        self.assertEqual(normalize_token("..."), "")

    def test_token_counts_differ_from_binary_document_counts(self) -> None:
        result = extract_trfs(self.sentences, self.decisions)
        words = {item["word"]: item for item in result["trfs"]}
        self.assertEqual(result["corpus"]["positive_sentences"], 2)
        self.assertEqual(result["corpus"]["negative_sentences"], 2)
        self.assertEqual(result["corpus"]["excluded_sentences"], 1)
        self.assertEqual(words["skill"]["token_count_skill_group"], 3)
        self.assertEqual(words["skill"]["token_count_all_groups"], 4)
        self.assertEqual(words["skill"]["document_count_skill_group"], 2)
        self.assertEqual(words["skill"]["document_count_all_groups"], 3)
        self.assertAlmostEqual(words["skill"]["frequency_ratio"], 4 / 3)
        self.assertAlmostEqual(words["skill"]["lift"], 4 / 3)
        self.assertNotIn("code", words)  # Present equally often in both labeled groups.
        self.assertNotIn("unseen", words)

    def test_strict_rho_threshold_and_mi_tie_order(self) -> None:
        at_threshold = extract_trfs(self.sentences, self.decisions, rho=4 / 3)
        above_threshold = extract_trfs(self.sentences, self.decisions, rho=4 / 3 + 0.0001)
        self.assertNotIn("skill", {item["word"] for item in at_threshold["trfs"]})
        self.assertIn("skill", {item["word"] for item in above_threshold["trfs"]})

        sentences = {1: "alpha", 2: "beta", 3: "other", 4: "other"}
        decisions = [
            {"idx": 1, "status": "accepted", "spans": [(0, 5)]},
            {"idx": 2, "status": "accepted", "spans": [(0, 4)]},
            {"idx": 3, "status": "negative", "spans": []},
            {"idx": 4, "status": "negative", "spans": []},
        ]
        result = extract_trfs(sentences, decisions, num_per_domain=1, min_positive_documents=1)
        self.assertEqual([item["word"] for item in result["trfs"]], ["alpha"])
        self.assertEqual(result["trfs"][0]["rank"], 1)
        self.assertAlmostEqual(
            binary_mutual_information(1, 1, 2, 4),
            0.25 * math.log(2) + 0.25 * math.log(2 / 3) + 0.5 * math.log(4 / 3),
        )

    def test_lift_excludes_negative_association_and_rare_positive_word(self) -> None:
        sentences = {
            1: "a skill",
            2: "a skill",
            3: "rare skill",
            4: "a",
            5: "a",
        }
        decisions = [
            {"idx": idx, "status": "accepted", "spans": [(0, len(sentences[idx]))]}
            for idx in (1, 2, 3)
        ] + [
            {"idx": idx, "status": "negative", "spans": []}
            for idx in (4, 5)
        ]
        result = extract_trfs(sentences, decisions)
        words = {item["word"]: item for item in result["trfs"]}
        self.assertEqual(set(words), {"skill"})
        self.assertAlmostEqual(words["skill"]["lift"], 5 / 3)
        self.assertEqual(result["parameters"]["min_positive_documents"], 2)
        self.assertEqual(result["schema_version"], RUN_SCHEMA)

    def test_repeated_span_uses_exact_offsets_and_validates_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sentences.json"
            decisions = root / "annotation" / "selected" / "decisions.jsonl"
            decisions.parent.mkdir(parents=True)
            (decisions.parent.parent / "manifest.json").write_text(
                json.dumps({**header("self_annotation"), "status": "completed"}), encoding="utf-8",
            )
            output = root / "trf.json"
            source.write_text(
                json.dumps([
                    {"idx": 1, "sentence": "code and code"},
                    {"idx": 2, "sentence": "other"},
                ]),
                encoding="utf-8",
            )
            base = {
                "idx": 1,
                "sentence": "code and code",
                "source_sha256": sha256_file(source),
                "status": "accepted",
                "has_skill": 1,
                "accepted_span_details": [{"text": "code", "start": 9, "end": 13}],
            }
            negative = {
                "idx": 2,
                "sentence": "other",
                "source_sha256": sha256_file(source),
                "status": "negative",
                "has_skill": 0,
                "accepted_span_details": [],
            }
            decisions.write_text(json.dumps(base) + "\n" + json.dumps(negative) + "\n", encoding="utf-8")
            result = run(source, decisions, output, min_positive_documents=1)
            self.assertEqual(result["trfs"][0]["word"], "code")
            self.assertEqual(result["trfs"][0]["token_count_skill_group"], 2)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["trfs"], result["trfs"])

            with self.assertRaises(FileExistsError):
                run(source, decisions, output, min_positive_documents=1)
            output.write_text("previous result\n", encoding="utf-8")
            for field, bad_value in (
                ("sentence", "wrong sentence"),
                ("source_sha256", "wrong hash"),
                ("accepted_span_details", [{"text": "code", "start": 0, "end": 3}]),
            ):
                with self.subTest(field=field):
                    invalid = {**base, field: bad_value}
                    decisions.write_text(json.dumps(invalid) + "\n" + json.dumps(negative) + "\n", encoding="utf-8")
                    with self.assertRaises(ValueError):
                        run(source, decisions, output, min_positive_documents=1)
                    self.assertEqual(output.read_text(encoding="utf-8"), "previous result\n")

    def test_missing_decision_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "cover every input"):
            validate_decisions([], {1: "sentence"}, "hash")


if __name__ == "__main__":
    unittest.main()
