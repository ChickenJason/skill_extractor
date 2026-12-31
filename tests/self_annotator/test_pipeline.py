from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from tests.run_fixtures import header
from self_annotator.validator import validate
from self_annotator.config import load_config
from common.io_utils import (  # noqa: E402
    atomic_write_json,
    atomic_write_jsonl,
    build_self_annotation_run_paths,
    load_json,
    read_jsonl,
    sha256_file,
)
from self_annotator.generate_prompts import (  # noqa: E402
    generate_prompts,
    load_prompt_template,
    validate_records,
)
from self_annotator.parse_answers import (  # noqa: E402
    extract_inline_spans,
    parse_raw_records,
    parse_response_content_detailed,
    inline_annotation_text,
)
from self_annotator.reaggregate import reaggregate_run  # noqa: E402
from self_annotator.records import ARTIFACTS, published_hashes
from self_annotator.selection import select_annotations  # noqa: E402
from self_annotator.consensus import (  # noqa: E402
    aggregate_records,
)


AGGREGATION = load_config(PROJECT_ROOT / "config" / "self_annotator_qwen.json")["aggregation"]


def annotation(sentence: str, *ranges: tuple[int, int]) -> dict:
    spans = [
        {"text": sentence[start:end], "start": start, "end": end}
        for start, end in ranges
    ]
    return {"has_skill": 1 if spans else 0, "spans": spans}


def annotation_for_text(sentence: str, *texts: str) -> dict:
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for text in texts:
        start = sentence.index(text, cursor)
        ranges.append((start, start + len(text)))
        cursor = start + len(text)
    return annotation(sentence, *ranges)


def parsed_sample(
    sample_index: int,
    sentence: str,
    value: dict | None,
    *,
    idx: int = 1,
    status: str = "ok",
    request_status: str = "ok",
) -> dict:
    return {
        "idx": idx,
        "sentence": sentence,
        "sample_index": sample_index,
        "request_status": request_status,
        "parse_status": status,
        "parse_error": None if status != "failed" else "failure",
        "annotation": value,
    }


def aggregate(samples: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    return aggregate_records(samples, AGGREGATION)


class PromptAndPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_config(PROJECT_ROOT / "config" / "self_annotator_qwen.json")
        self.template = load_prompt_template(
            PROJECT_ROOT / self.config["prompt"]["template"]
        )

    def test_prompt_contract_is_unchanged(self) -> None:
        self.assertEqual(set(self.config["prompt"]), {"template"})
        self.assertEqual(self.template.count("<sentence_json>"), 1)
        self.assertIn('"annotated_sentence"', self.template)
        self.assertIn("<skill>", self.template)
        self.assertIn("character-for-character identical", self.template)

    def test_only_active_templates_and_configs(self):
        expected = {
            "qwen": ("qwen3.7-plus", "skill_annotation_qwen.txt", False),
            "qwen_20260526": ("qwen3.7-plus-2026-05-26", "skill_annotation_qwen.txt", False),
            "gpt6_luna": ("gpt-6-luna", "skill_annotation_gpt.txt", True),
            "gpt6_sol": ("gpt-6-sol", "skill_annotation_gpt.txt", True),
        }
        for name, (model, filename, strict) in expected.items():
            with self.subTest(profile=name):
                config = load_config(PROJECT_ROOT / "config" / f"self_annotator_{name}.json")
                self.assertNotIn("version", config)
                self.assertEqual(config["model"]["name"], model)
                self.assertIs(config["model"]["strict_schema"], strict)
                path = f"code/self_annotator/prompt_template/{filename}"
                self.assertEqual(config["prompt"], {"template": path})
                self.assertTrue((PROJECT_ROOT / path).is_file())

    def test_prompt_templates_render_independently_of_profiles(self):
        template_root = PROJECT_ROOT / "code/self_annotator/prompt_template"
        for path in template_root.glob("*.txt"):
            with self.subTest(template=path.name):
                template = load_prompt_template(path)
                prompts = generate_prompts([{"idx": 1, "sentence": "SQL"}], template)
                self.assertEqual(set(prompts[0]), {"idx", "sentence", "prompt"})
                self.assertIn('"SQL"', prompts[0]["prompt"])

    def test_profiles_expand_independently_and_allow_explicit_settings(self):
        base = PROJECT_ROOT / "config"
        defaults = load_json(base / "annotation_defaults.json")
        for path in base.glob("self_annotator_*.json"):
            profile = load_json(path)
            full = load_config(path)
            self.assertNotIn("input", full)
            self.assertEqual(full["aggregation"], AGGREGATION)
            self.assertEqual(full["generation"], defaults["generation"])
            self.assertEqual(full["model"], {**defaults["model"], **profile["model"]})
            full["generation"]["temperature"] = 0
            self.assertEqual(load_config(path)["generation"]["temperature"], 0.7)
        profile = load_json(base / "self_annotator_qwen.json")
        full = load_config(base / "self_annotator_qwen.json")
        full["generation"]["temperature"] = 0
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom.json"
            atomic_write_json(path, full)
            with self.assertRaisesRegex(ValueError, "Consensus settings"):
                load_config(path)
            atomic_write_json(path, {k: v for k, v in full.items() if k != "aggregation"})
            self.assertEqual(load_config(path), full)
            atomic_write_json(path, {"model": full["model"], "generation": full["generation"], "provider": full["provider"]})
            with self.assertRaisesRegex(KeyError, "Missing config fields"):
                load_config(path)
            atomic_write_json(path.with_name("annotation_defaults.json"), defaults)
            atomic_write_json(path, {**profile, "generation": {"temperature": 0}})
            self.assertEqual(load_config(path), full)
            atomic_write_json(path, {**profile, "provider": {"name": "openaii"}})
            with self.assertRaisesRegex(ValueError, "Unknown provider"):
                load_config(path)
            atomic_write_json(path, {**profile, "prompt_version": "obsolete"})
            with self.assertRaisesRegex(ValueError, "Unexpected config"):
                load_config(path)

    def test_prompt_generation_json_quotes_sentence(self) -> None:
        records = validate_records([{"idx": 7, "sentence": 'Use "C++".'}])
        prompts = generate_prompts(
            records, self.template
        )
        self.assertIn(json.dumps('Use "C++".', ensure_ascii=False), prompts[0]["prompt"])

    def test_dataset_hash_and_external_working_directory(self) -> None:
        dataset_path = PROJECT_ROOT / "data" / "raw" / "skill_sentences.json"
        self.assertEqual(len(load_json(dataset_path)), 326)
        self.assertEqual(
            sha256_file(dataset_path),
            "0c426247d64c23db7228edb20400565161e671f715abe1351fe609ed813d27a8",
        )
        script = PROJECT_ROOT / "code" / "self_annotator" / "runner.py"
        with tempfile.TemporaryDirectory() as directory:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--run-id",
                    "validate-only",
                    "--config",
                    "config/self_annotator_qwen.json",
                    "--input",
                    "data/raw/skill_sentences.json",
                    "--validate-only",
                ],
                cwd=directory,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)


class InlineParserTests(unittest.TestCase):
    def test_positive_negative_and_offsets(self) -> None:
        sentence = "Experience in project planning."
        positive = {"annotated_sentence": "Experience in <skill>project planning</skill>."}
        self.assertEqual(
            parse_response_content_detailed(json.dumps(positive), sentence)["annotation"],
            annotation_for_text(sentence, "project planning"),
        )
        self.assertEqual(
            parse_response_content_detailed(json.dumps({"annotated_sentence": sentence}), sentence)["annotation"],
            {"has_skill": 0, "spans": []},
        )

    def test_direct_fenced_and_projected_json(self) -> None:
        sentence = "Use Python ."
        direct = json.dumps({"annotated_sentence": "Use <skill>Python</skill> ."})
        self.assertEqual(parse_response_content_detailed(direct, sentence)["parse_status"], "ok")
        self.assertEqual(parse_response_content_detailed(f"```json\n{direct}\n```", sentence)["parse_status"], "recovered")
        projected = parse_response_content_detailed(
            json.dumps({"annotated_sentence": "Use <skill>Python</skill>."}), sentence
        )
        self.assertEqual(projected["parse_status"], "recovered")
        self.assertEqual(projected["reconstruction_status"], "projected")

    def test_malformed_and_ambiguous_payloads_fail(self) -> None:
        sentence = "research and research"
        ambiguous = parse_response_content_detailed(
            json.dumps({"annotated_sentence": "Do <skill>research</skill>"}), sentence
        )
        self.assertEqual(ambiguous["parse_status"], "failed")
        with self.assertRaises(ValueError):
            value = {"annotated_sentence": "<skill><skill>x</skill></skill>"}
            extract_inline_spans(inline_annotation_text(value), "x")

    def test_repeated_surface_forms_and_parser_label_ids(self) -> None:
        sentence = "research and research"
        _, spans = extract_inline_spans(
            "<skill>research</skill> and <skill>research</skill>", sentence
        )
        self.assertEqual([span["start"] for span in spans], [0, 13])
        raw = [{
            "idx": 9,
            "sentence": sentence,
            "model": "fake",
            "samples": [{
                "sample_index": sample_index,
                "status": "ok",
                "content": json.dumps({
                    "annotated_sentence": "<skill>research</skill> and <skill>research</skill>"
                }),
            } for sample_index in range(5)],
        }]
        parsed = parse_raw_records(raw)
        self.assertEqual(
            [span["label_id"] for span in parsed[0]["annotation"]["spans"]],
            ["span:9:0:8", "span:9:13:21"],
        )
        self.assertNotIn("bio_tags", parsed[0])
        self.assertNotIn("alignment_warnings", parsed[0])


class ExistenceGateTests(unittest.TestCase):
    def test_has_skill_vote_counts_zero_through_five(self) -> None:
        sentence = "Use Python."
        positive = annotation_for_text(sentence, "Python")
        negative = annotation(sentence)
        expected = {
            0: "negative",
            1: "negative",
            2: "unsolved",
            3: "accepted",
            4: "accepted",
            5: "accepted",
        }
        for has_votes, status in expected.items():
            with self.subTest(has_votes=has_votes):
                samples = [
                    parsed_sample(index, sentence, positive if index < has_votes else negative)
                    for index in range(5)
                ]
                consensus, _, _ = aggregate(samples)
                self.assertEqual(consensus[0]["status"], status)

    def test_failed_samples_are_not_no_skill_votes(self) -> None:
        sentence = "Use Python."
        positive = annotation_for_text(sentence, "Python")
        negative = annotation(sentence)
        samples = [
            parsed_sample(0, sentence, positive),
            parsed_sample(1, sentence, negative),
            parsed_sample(2, sentence, negative),
            parsed_sample(3, sentence, negative),
            parsed_sample(4, sentence, None, status="failed"),
        ]
        consensus, _, _ = aggregate(samples)
        self.assertEqual(consensus[0]["status"], "unsolved")
        self.assertEqual(consensus[0]["existence_consensus"]["no_skill_votes"], 3)

    def test_insufficient_valid_samples_abstain(self) -> None:
        sentence = "Use Python."
        positive = annotation_for_text(sentence, "Python")
        samples = [
            parsed_sample(index, sentence, positive if index < 2 else None,
                          status="ok" if index < 2 else "failed")
            for index in range(5)
        ]
        consensus, _, _ = aggregate(samples)
        self.assertEqual(consensus[0]["status"], "abstained")

    def test_four_valid_no_skill_votes_are_negative(self) -> None:
        sentence = "Use Python."
        samples = [parsed_sample(index, sentence, annotation(sentence)) for index in range(4)]
        samples.append(parsed_sample(4, sentence, None, status="failed"))
        consensus, _, uncertainty = aggregate(samples)
        self.assertEqual(consensus[0]["status"], "negative")
        self.assertEqual(uncertainty[0]["valid_sample_indexes"], [0, 1, 2, 3])
        self.assertEqual(uncertainty[0]["sample_label_ids"], {"0": [], "1": [], "2": [], "3": []})

    def test_thresholds_scale_per_sentence_with_valid_answers(self) -> None:
        sentence = "Use Python."
        positive = annotation_for_text(sentence, "Python")
        negative = annotation(sentence)
        expected = [
            # valid answers, positive votes, positive threshold, negative threshold, outcome
            (0, 0, 0.0, 0.0, "abstained"),
            (1, 1, 0.6, 0.8, "abstained"),
            (2, 2, 1.2, 1.6, "abstained"),
            (3, 0, 1.8, 2.4, "negative"),
            (3, 1, 1.8, 2.4, "unsolved"),
            (3, 2, 1.8, 2.4, "accepted"),
            (4, 1, 2.4, 3.2, "unsolved"),
            (4, 2, 2.4, 3.2, "unsolved"),
            (4, 3, 2.4, 3.2, "accepted"),
            (5, 2, 3.0, 4.0, "unsolved"),
        ]
        samples = []
        for idx, (count, yes, *_) in enumerate(expected):
            for i in range(5):
                if i >= count:
                    samples.append(parsed_sample(i, sentence, None, idx=idx, status="failed"))
                else:
                    samples.append(parsed_sample(i, sentence, positive if i < yes else negative, idx=idx))
        decisions, audits, evidence = aggregate(samples)
        self.assertEqual([r["idx"] for r in decisions], [r["idx"] for r in audits])
        self.assertEqual([r["idx"] for r in decisions], [r["idx"] for r in evidence])
        for row, audit, sample, case in zip(decisions, audits, evidence, expected, strict=True):
            count, yes, yes_min, no_min, status = case
            with self.subTest(count=count, yes=yes):
                votes = row["existence_consensus"]
                self.assertEqual(row["status"], status)
                self.assertEqual(set(row), {"idx", "sentence", "status", "has_skill", "spans",
                                            "existence_consensus", "accepted_span_details", "reasons"})
                self.assertEqual(set(votes), {"valid_votes", "invalid_votes", "has_skill_votes",
                                              "no_skill_votes", "outcome", "required_support", "required_no_skill"})
                self.assertEqual(set(audit), {"idx", "min_valid_samples", "vote_thresholds",
                                              "invalid_samples", "exact_labels", "explained_variants",
                                              "families", "accepted_span_conflicts", "weighting_applied", "weighting_skip_reason"})
                self.assertEqual(set(sample), {"idx", "valid_sample_indexes", "sample_label_ids"})
                self.assertEqual(sample["valid_sample_indexes"], list(range(count)))
                self.assertEqual(votes["valid_votes"], count)
                self.assertEqual(audit["min_valid_samples"], 3)
                self.assertEqual(votes["no_skill_votes"], count - yes)
                self.assertEqual(audit["vote_thresholds"], {
                    "min_has_skill_votes": (count*3+4)//5, "min_no_skill_votes": (count*4+4)//5,
                })
        self.assertEqual(AGGREGATION["min_support_ratio"], .6)

    def test_invalid_answers_have_the_same_effect_regardless_of_failure_stage(self) -> None:
        sentence = "Use Python."
        raw = _raw_record(1, sentence, False)
        raw["samples"][0]["content"] = "not JSON"
        raw["samples"][1] = {"sample_index": 1, "status": "failed", "error": {"message": "timeout"}}
        parsed = parse_raw_records([raw])
        self.assertEqual([s["parse_status"] for s in parsed[:2]], ["failed", "failed"])
        self.assertEqual([s["request_status"] for s in parsed[:2]], ["ok", "failed"])
        decisions, audits, _ = aggregate(parsed)
        result = decisions[0]
        votes = result["existence_consensus"]
        self.assertEqual((votes["valid_votes"], votes["no_skill_votes"]), (3, 3))
        self.assertEqual(audits[0]["vote_thresholds"]["min_no_skill_votes"], 3)
        self.assertEqual(result["status"], "negative")
        parsed[0] = parsed_sample(0, sentence, None, status="failed", request_status="failed")
        self.assertEqual(aggregate(parsed)[0][0], result)
        # Even a successful parse cannot vote if its span fails source validation.
        invalid = annotation_for_text(sentence, "Python")
        invalid["spans"][0]["text"] = "Java"
        parsed[0] = parsed_sample(0, sentence, invalid)
        self.assertEqual(aggregate(parsed)[0][0], result)

    def test_missing_or_extra_sample_index_is_structural_error(self) -> None:
        sentence = "Use Python."
        samples = [parsed_sample(index, sentence, annotation(sentence)) for index in range(5)]
        samples[-1]["sample_index"] = 5
        with self.assertRaisesRegex(ValueError, "exactly sample_index 0..4"):
            aggregate(samples)


class SpanConsensusTests(unittest.TestCase):
    def test_exact_three_of_five_and_formal_string_interface(self) -> None:
        sentence = "Use Python."
        positive = annotation_for_text(sentence, "Python")
        samples = [
            parsed_sample(index, sentence, positive if index < 3 else annotation(sentence))
            for index in range(5)
        ]
        consensus, audit, uncertainty = aggregate(samples)
        self.assertEqual(consensus[0]["status"], "accepted")
        self.assertEqual(consensus[0]["spans"], ["Python"])
        self.assertEqual(consensus[0]["accepted_span_details"][0]["accepted_by"], "exact_vote")
        self.assertNotIn("sample_indexes", consensus[0]["accepted_span_details"][0])
        self.assertEqual(audit[0]["exact_labels"], [{
            "label_id": "span:1:4:10", "text": "Python", "start": 4, "end": 10,
            "sample_indexes": [0, 1, 2], "exact_votes": 3, "is_accepted": True,
        }])
        formal, _ = select_annotations(consensus)
        self.assertEqual(formal[0]["spans"], ["Python"])
        self.assertEqual(uncertainty, [{
            "idx": 1,
            "valid_sample_indexes": [0, 1, 2, 3, 4],
            "sample_label_ids": {
                "0": ["span:1:4:10"], "1": ["span:1:4:10"], "2": ["span:1:4:10"],
                "3": [], "4": [],
            },
        }])

    def test_multi_target_explained_variant(self) -> None:
        sentence = "Python SQL"
        separate = annotation_for_text(sentence, "Python", "SQL")
        broad = annotation_for_text(sentence, "Python SQL")
        samples = [parsed_sample(index, sentence, separate) for index in range(4)]
        samples.append(parsed_sample(4, sentence, broad))
        consensus, audit, _ = aggregate(samples)
        self.assertEqual(consensus[0]["status"], "accepted")
        self.assertEqual(consensus[0]["spans"], ["Python", "SQL"])
        explained = audit[0]["explained_variants"][0]
        self.assertEqual(len(explained["explained_by_label_ids"]), 2)

    def test_repeated_text_at_distinct_offsets_is_preserved(self) -> None:
        sentence = "research and research"
        value = annotation_for_text(sentence, "research", "research")
        consensus, _, _ = aggregate(
            [parsed_sample(index, sentence, value) for index in range(5)]
        )
        self.assertEqual(consensus[0]["spans"], ["research", "research"])
        details = consensus[0]["accepted_span_details"]
        self.assertNotEqual(details[0]["start"], details[1]["start"])

    def test_family_support_one_two_are_noise(self) -> None:
        sentence = "Python and SQL"
        python = annotation_for_text(sentence, "Python")
        both = annotation_for_text(sentence, "Python", "SQL")
        for support in (1, 2):
            with self.subTest(support=support):
                samples = [
                    parsed_sample(index, sentence, both if index < support else python)
                    for index in range(5)
                ]
                consensus, audit, _ = aggregate(samples)
                self.assertEqual(consensus[0]["status"], "accepted")
                sql_id = next(label["label_id"] for label in audit[0]["exact_labels"] if label["text"] == "SQL")
                sql_family = next(
                    family for family in audit[0]["families"]
                    if family["members"] == [sql_id]
                )
                self.assertEqual(sql_family["support"], support)

    def test_family_support_three_uses_weighted_boundary(self) -> None:
        sentence = "Python and project planning"
        python = annotation_for_text(sentence, "Python")
        broad = annotation_for_text(sentence, "Python", "project planning")
        narrow = annotation_for_text(sentence, "Python", "planning")
        samples = [
            parsed_sample(0, sentence, broad),
            parsed_sample(1, sentence, broad),
            parsed_sample(2, sentence, narrow),
            parsed_sample(3, sentence, python),
            parsed_sample(4, sentence, python),
        ]
        consensus, audit, _ = aggregate(samples)
        self.assertEqual(consensus[0]["status"], "accepted")
        self.assertEqual(consensus[0]["spans"], ["Python", "project planning"])
        detail = consensus[0]["accepted_span_details"][1]
        self.assertEqual(detail["accepted_by"], "weighted_cluster")
        family = next(family for family in audit[0]["families"] if family["support"] == 3)
        self.assertEqual(family["winner_label_id"], detail["label_id"])

    def test_tied_family_prevents_publishing_other_exact_spans(self) -> None:
        sentence = "Python and project planning"
        python = annotation_for_text(sentence, "Python")
        broad = annotation_for_text(sentence, "Python", "project planning")
        narrow = annotation_for_text(sentence, "Python", "planning")
        samples = [
            parsed_sample(0, sentence, broad),
            parsed_sample(1, sentence, broad),
            parsed_sample(2, sentence, narrow),
            parsed_sample(3, sentence, narrow),
            parsed_sample(4, sentence, python),
        ]
        consensus, audit, _ = aggregate(samples)
        self.assertEqual(consensus[0]["status"], "unsolved")
        self.assertIn("family_boundary_tie", consensus[0]["reasons"])
        self.assertEqual(consensus[0]["spans"], [])
        self.assertTrue(audit[0]["exact_labels"][0]["is_accepted"])
        self.assertEqual(audit[0]["families"][0]["outcome"], "unresolved")

    def test_support_five_boundary_weighted_clusters(self) -> None:
        sentence = "Use project planning skills."
        broad = annotation_for_text(sentence, "project planning")
        narrow = annotation_for_text(sentence, "planning")
        extended = annotation_for_text(sentence, "planning skills")
        samples = [
            parsed_sample(0, sentence, broad),
            parsed_sample(1, sentence, broad),
            parsed_sample(2, sentence, narrow),
            parsed_sample(3, sentence, narrow),
            parsed_sample(4, sentence, extended),
        ]
        consensus, _, _ = aggregate(samples)
        self.assertEqual(consensus[0]["status"], "accepted")
        self.assertEqual(consensus[0]["spans"], ["planning"])
        self.assertEqual(
            consensus[0]["accepted_span_details"][0]["accepted_by"],
            "weighted_cluster",
        )

    def test_split_merge_conflict_prevents_single_span_selection(self) -> None:
        sentence = "communication and collaboration"
        split = annotation_for_text(sentence, "communication", "collaboration")
        merged = annotation_for_text(sentence, sentence)
        values = [split, split, merged, annotation(sentence), annotation(sentence)]
        consensus, audits, _ = aggregate([parsed_sample(i, sentence, v) for i, v in enumerate(values)])
        self.assertEqual(consensus[0]["status"], "unsolved")
        self.assertIn("family_split_merge_conflict", consensus[0]["reasons"])
        family = audits[0]["families"][0]
        self.assertEqual(family["support"], 3)
        self.assertEqual(family["conflict_sample_indexes"], [0, 1])

    def test_middle_boundary_can_win_in_nested_and_chained_families(self) -> None:
        long_sentence = "Develop our atomic-scale model for SCR catalysis."
        broad = annotation_for_text(long_sentence, "atomic-scale model for SCR catalysis")
        middle = annotation_for_text(long_sentence, "model for SCR catalysis")
        short = annotation_for_text(long_sentence, "SCR catalysis")
        long_samples = [
            parsed_sample(0, long_sentence, broad),
            parsed_sample(1, long_sentence, broad),
            parsed_sample(2, long_sentence, middle),
            parsed_sample(3, long_sentence, middle),
            parsed_sample(4, long_sentence, short),
        ]
        consensus, audits, _ = aggregate(long_samples)
        self.assertEqual(consensus[0]["status"], "accepted")
        self.assertEqual(consensus[0]["spans"], ["model for SCR catalysis"])
        family = audits[0]["families"][0]
        self.assertEqual(max(c["direct_support"] for c in family["candidates"]), 5)
        self.assertEqual(set(family["members"]), {label["label_id"] for label in audits[0]["exact_labels"]})

        chain_sentence = "alpha beta gamma delta"
        ranges = ((0, 10), (6, 16), (11, 22))
        chain_samples = [
            parsed_sample(index, chain_sentence, annotation(chain_sentence, ranges[0 if index < 2 else 1 if index < 4 else 2]))
            for index in range(5)
        ]
        consensus, audits, _ = aggregate(chain_samples)
        self.assertEqual(consensus[0]["status"], "accepted")
        self.assertEqual(consensus[0]["spans"], ["beta gamma"])
        self.assertEqual(consensus[0]["accepted_span_details"][0]["accepted_by"], "weighted_cluster")
        self.assertEqual(audits[0]["families"][0]["support"], 5)

    def test_two_overlapping_votes_among_three_valid_answers_keep_original_indexes(self) -> None:
        sentence = "Use project planning."
        samples = [
            parsed_sample(0, sentence, None, status="failed", request_status="failed"),
            parsed_sample(1, sentence, annotation(sentence)),
            parsed_sample(2, sentence, None, status="failed"),
            parsed_sample(3, sentence, annotation_for_text(sentence, "project planning")),
            parsed_sample(4, sentence, annotation_for_text(sentence, "planning"), status="recovered"),
        ]
        consensus, audit, uncertainty = aggregate(samples)
        self.assertEqual(consensus[0]["status"], "unsolved")
        self.assertIn("family_boundary_tie", consensus[0]["reasons"])
        self.assertEqual(audit[0]["vote_thresholds"]["min_has_skill_votes"], 2)
        self.assertEqual(audit[0]["families"][0]["sample_indexes"], [3, 4])
        self.assertEqual(uncertainty[0]["valid_sample_indexes"], [1, 3, 4])

    def test_two_exact_votes_among_three_valid_answers_skip_weighting(self) -> None:
        sentence = "Use project planning."
        anchor = annotation_for_text(sentence, "planning")
        broad = annotation_for_text(sentence, "project planning")
        samples = [
            parsed_sample(0, sentence, anchor),
            parsed_sample(1, sentence, anchor),
            parsed_sample(2, sentence, broad),
            parsed_sample(3, sentence, None, status="failed"),
            parsed_sample(4, sentence, None, status="failed"),
        ]
        consensus, audit, _ = aggregate(samples)
        self.assertEqual(consensus[0]["status"], "accepted")
        self.assertEqual(consensus[0]["spans"], ["planning"])
        self.assertEqual(consensus[0]["accepted_span_details"][0]["accepted_by"], "exact_vote")
        self.assertEqual(audit[0]["families"], [])


def _raw_record(idx: int, sentence: str, positive: bool) -> dict:
    annotated = sentence.replace("Python", "<skill>Python</skill>") if positive else sentence
    return {
        "idx": idx,
        "sentence": sentence,
        "prompt": "unchanged prompt", "run_id": "source-five", "created_at": "fixture",
        "model": "fake-model",
        "status": "complete",
        "samples": [
            {
                "sample_index": index,
                "status": "ok",
                "content": json.dumps({"annotated_sentence": annotated}),
            }
            for index in range(5)
        ],
    }


class OfflineReplayTests(unittest.TestCase):
    def test_published_hashes_cover_only_reproducible_artifacts(self) -> None:
        names = (
            "parsed/samples.jsonl",
            "aggregated/consensus.jsonl",
            "aggregated/aggregation_audit.jsonl",
            "aggregated/uncertainty_audit.jsonl",
            "selected/decisions.jsonl",
            "selected/annotations.json",
        )
        self.assertEqual(ARTIFACTS, names)
        with tempfile.TemporaryDirectory() as directory:
            paths = build_self_annotation_run_paths(Path(directory), {"runs_root": "."}, "derived")
            for name in names:
                write = atomic_write_jsonl if name.endswith(".jsonl") else atomic_write_json
                write(paths.root / name, [{"name": name}])
            summary = paths.selected / "summary.json"
            atomic_write_json(summary, {"updated_at": "first"})
            hashes = published_hashes(paths)
            self.assertEqual(hashes, {name: sha256_file(paths.root / name) for name in names})
            atomic_write_json(summary, {"updated_at": "later"})
            self.assertEqual(published_hashes(paths), hashes)

    def test_legacy_source_rejected_without_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            raw_path = source / "raw" / "responses.jsonl"
            records = [
                _raw_record(1, "Use Python.", True),
                _raw_record(2, "No explicit skill.", False),
            ]
            atomic_write_jsonl(raw_path, records)
            prompts = source / "prompts/records.json"
            atomic_write_json(prompts, [{k: r[k] for k in ("idx", "sentence", "prompt")} for r in records])
            atomic_write_json(
                source / "manifest.json",
                {
                    **header("self_annotation"), "run_id": "source-five",
                    "status": "completed",
                    "settings": {
                        "annotation_schema": "skill-inline-span-v1",
                        "selected_count": 2, "generation": {"samples": 5},
                        "model": {"name": "fake-model"}, "limit": None,
                        "dataset_id": "fixture", "input_sha256": "a" * 64,
                    },
                },
            )
            before = sha256_file(raw_path)
            config = load_config(PROJECT_ROOT / "config" / "self_annotator_qwen.json")
            config["output"]["runs_root"] = str(root / "derived")
            with self.assertRaises(ValueError):
                reaggregate_run(source_root=source, run_id="offline-test", config=config)
            self.assertEqual(before, sha256_file(raw_path))
            self.assertFalse((root / "derived").exists())
