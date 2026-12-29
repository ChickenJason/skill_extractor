from __future__ import annotations

import io
import json
import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from threading import Event, get_ident
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from tests.run_fixtures import publish_decisions, publish_targets, trf_metadata
from common.run_contract import STAGES
from common.io_utils import read_jsonl, sha256_file  # noqa: E402
from common import inference_outputs, qwen_runtime, skill_spans
from demo_retrieval import core as retrieval, ranking
from self_annotator.config import load_config
from trf_inference import AskQwen_trf, core, runner  # noqa: E402


FIXTURE_PATHS = {
    "demo_input": "data/raw/skill_sentences.json",
    "decisions": "output/self_annotator/annotation-fixture/selected/decisions.jsonl",
    "demo_embeddings": "output/context_embeddings/skill_sentences.pkl",
    "query_input": "data/raw/fixture_queries.json",
    "query_embeddings": "output/context_embeddings/fixture_queries.pkl",
    "trf_input": "output/TRF/trf.json",
    "trf_embeddings": "output/context_embeddings/TRF_trf.pkl",
}
REQUIRED_CLI = [
    "--example-set", FIXTURE_PATHS["demo_input"],
    "--test-set", FIXTURE_PATHS["query_input"],
    "--decisions", FIXTURE_PATHS["decisions"],
    "--trf-input", FIXTURE_PATHS["trf_input"],
    "--trf-embeddings", FIXTURE_PATHS["trf_embeddings"],
]


def decision(idx: int, sentence: str, source_hash: str, *, status: str = "accepted",
             exact_votes: int = 5, existence_votes: int = 5) -> dict:
    positive = status == "accepted"
    return {
        "idx": idx,
        "sentence": sentence,
        "source_sha256": source_hash,
        "status": status,
        "has_skill": 1 if positive else 0,
        "accepted_span_details": [
            {"label_id": f"span:{idx}:0:{len(sentence)}", "text": sentence,
             "start": 0, "end": len(sentence), "exact_votes": exact_votes,
             "sample_indexes": list(range(exact_votes)),
             "accepted_by": "exact_vote"}
        ] if positive else [],
        "existence_consensus": {
            "valid_votes": 5,
            "invalid_votes": 0,
            "has_skill_votes": existence_votes if positive else 5 - existence_votes,
            "no_skill_votes": 5 - existence_votes if positive else existence_votes,
        },
    }


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_pickle(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(value))


class FakeClient:
    def __init__(self, responses: list[str] | None = None, fail_at: int | None = None) -> None:
        self.responses = responses or [
            '{"trfs": ["sql"]}',
            '{"annotated_sentence": "<skill>SQL</skill>"}',
        ]
        self.fail_at = fail_at
        self.messages: list[list[dict[str, str]]] = []
        self.call_parameters: list[tuple[float, int]] = []

    def chat(self, messages: list[dict[str, str]], *, temperature: float,
             max_tokens: int) -> dict:
        self.messages.append([dict(message) for message in messages])
        self.call_parameters.append((temperature, max_tokens))
        number = len(self.messages)
        if number == self.fail_at:
            raise TimeoutError("request failed")
        return {
            "content": self.responses[number - 1],
            "response_id": f"id-{number}",
            "finish_reason": "stop",
            "attempts": 1,
            "latency_ms": 1,
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        }


class TrfCoreTests(unittest.TestCase):
    def test_idx_alignment_and_query_label_discard(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sentences.json"
            write_json(source, [
                {"idx": 3, "sentence": "third", "label": "SECRET"},
                {"idx": 1, "sentence": "first", "gold_spans": ["SECRET"]},
            ])
            records = retrieval.load_sentences(source)
            self.assertEqual(records, [
                {"idx": 1, "sentence": "first"}, {"idx": 3, "sentence": "third"}
            ])
            embeddings = root / "embeddings.pkl"
            write_pickle(embeddings, {3: [0, 1], 1: [1, 0]})
            vectors, dim = retrieval.load_embeddings(embeddings, {1, 3}, name="test")
            self.assertEqual(dim, 2)
            self.assertEqual(vectors[1], (1.0, 0.0))
            for bad in ({1: [1, 0]}, {1: [1, 0], 3: [0, 1], 4: [1, 1]}):
                write_pickle(embeddings, bad)
                with self.assertRaisesRegex(ValueError, "align"):
                    retrieval.load_embeddings(embeddings, {1, 3}, name="test")
            write_pickle(embeddings, {True: [1, 0], 3: [0, 1]})
            with self.assertRaisesRegex(ValueError, "wrong type"):
                retrieval.load_embeddings(embeddings, {1, 3}, name="test")
            write_json(source, [{"idx": 1, "sentence": "a"}, {"idx": 1, "sentence": "b"}])
            with self.assertRaisesRegex(ValueError, "duplicate idx"):
                retrieval.load_sentences(source)

    def test_decision_alignment_and_consistency_formula(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "demos.json"
            records = [{"idx": 1, "sentence": "SQL"}, {"idx": 2, "sentence": "none"}]
            write_json(source, records)
            digest = sha256_file(source)
            positive = decision(1, "SQL", digest, exact_votes=3, existence_votes=5)
            negative = decision(2, "none", digest, status="negative", existence_votes=4)
            self.assertAlmostEqual(ranking.score_decision(positive)["score"], 3.0)
            self.assertAlmostEqual(ranking.score_decision(negative)["score"], 4.0)
            loaded = retrieval.load_decisions([negative, positive], records)
            self.assertEqual(set(loaded), {1, 2})
            self.assertEqual(loaded[1]["score_source"]["accepted_span_exact_votes"], [3])
            with self.assertRaisesRegex(ValueError, "cover every"):
                retrieval.load_decisions([positive], records)
            with self.assertRaisesRegex(ValueError, "does not match"):
                retrieval.load_decisions([positive, {**negative, "sentence": "different"}], records)

    def test_retrieval_ties_self_exclusion_shortage_and_trf_top_k(self) -> None:
        def retrieve(query, inputs, *, neighbors, examples, trf_top_k):
            evidence = retrieval.retrieve(query, inputs, neighbors=neighbors, examples=examples)
            return core.attach_trfs(evidence, inputs, trf_top_k=trf_top_k)

        score = {"score": 1.0}
        inputs = {
            "demos": [
                {"idx": 1, "sentence": "SQL", "status": "accepted", "score_source": score},
                {"idx": 2, "sentence": "second", "status": "negative", "score_source": score},
                {
                    "idx": 3, "sentence": "third", "status": "accepted",
                    "score_source": {"score": 0.8},
                },
            ],
            "demo_vectors": {1: (1.0, 0.0), 2: (1.0, 0.0), 3: (0.0, 1.0)},
            "query_vectors": {1: (1.0, 0.0)},
            "trf_words": ["second", "first", "third"],
            "trf_vectors": {
                "second": (1.0, 0.0), "first": (1.0, 0.0), "third": (0.0, 1.0)
            },
            "same_dataset": False,
        }
        query = {"idx": 1, "sentence": "SQL"}
        evidence = retrieve(query, inputs, neighbors=50, examples=16, trf_top_k=5)
        self.assertEqual([item["idx"] for item in evidence["nearest"]], [2, 3])
        self.assertEqual([item["idx"] for item in evidence["demonstrations"]], [2, 3])
        self.assertEqual(
            [item["word"] for item in evidence["demonstrations"][0]["trfs"]],
            ["second", "first", "third"],
        )
        evidence = retrieve(query, inputs, neighbors=2, examples=1, trf_top_k=2)
        self.assertEqual([item["word"] for item in evidence["demonstrations"][0]["trfs"]],
                         ["second", "first"])
        inputs["demos"][1]["score_source"] = {"score": 0.7}
        inputs["demos"][2]["score_source"] = {"score": 1.0}
        self.assertEqual(
            [item["idx"] for item in retrieve(query, inputs, neighbors=2,
                                                   examples=2, trf_top_k=1)["demonstrations"]],
            [3, 2],
        )
        inputs["same_dataset"] = True
        inputs["demos"][0]["sentence"] = "changed"
        self.assertEqual(
            [item["idx"] for item in retrieve(query, inputs, neighbors=50,
                                                   examples=16, trf_top_k=5)["nearest"]],
            [2, 3],
        )
        inputs["same_dataset"] = False
        self.assertEqual(
            [item["idx"] for item in retrieve(query, inputs, neighbors=50,
                                                   examples=16, trf_top_k=5)["nearest"]],
            [1, 2, 3],
        )

    def test_dimension_and_bad_vector(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vectors.pkl"
            for vector in ([1, 2, 3], [0, 0], [float("nan"), 1]):
                write_pickle(path, {1: vector})
                with self.assertRaisesRegex(ValueError, "dimension|zero|non-finite"):
                    retrieval.load_embeddings(path, {1}, name="query", dimension=2)

    def test_stage3_strict_spans_and_no_skill(self) -> None:
        sentence = "SQL and SQL"
        valid = skill_spans.parse_stage3_with_annotation('{"annotated_sentence":"<skill>SQL</skill> and <skill>SQL</skill>"}',
            sentence,
        )[0]
        self.assertTrue(valid["has_skill"])
        self.assertEqual([item["start"] for item in valid["spans"]], [0, 8])
        self.assertEqual(
            skill_spans.parse_stage3_with_annotation('{"annotated_sentence":"SQL and SQL"}', sentence)[0],
            {"has_skill": False, "spans": []},
        )
        bad_values = [
            '{"has_skill":true,"spans":[]}',
            '{"annotated_sentence":"SQL and SQL","has_skill":false}',
            '{"annotated_sentence":123}',
            '{"annotated_sentence":"<skill>SQL and SQL"}',
            '{"annotated_sentence":"SQL</skill> and SQL"}',
            '{"annotated_sentence":"<skill><skill>SQL</skill></skill> and SQL"}',
            '{"annotated_sentence":"<skill></skill>SQL and SQL"}',
            '{"annotated_sentence":"SQL<skill> </skill>and SQL"}',
            '{"annotated_sentence":"<skill>SQL</skill> and Sql"}',
        ]
        for raw in bad_values:
            with self.subTest(raw=raw), self.assertRaises((ValueError, TypeError)):
                skill_spans.parse_stage3_with_annotation(raw, sentence)[0]

    def test_stage3_recovers_only_known_mojibake_outside_tags(self) -> None:
        exact, audit = skill_spans.parse_response_with_reconstruction(
            '{"annotated_sentence":"<skill>SQL</skill> ready"}',
            "SQL ready",
        )
        self.assertEqual(exact, {"has_skill": True, "spans": [
            {"text": "SQL", "start": 0, "end": 3}
        ]})
        self.assertEqual(audit, {"status": "exact", "replacements": []})

        for original, repaired in (
            ("\x92", "'"), ("\x92", "’"), ("\x95", "•"),
            ("\x97", "—"), ("\x97", "-"), ("\x85", "…"),
        ):
            with self.subTest(original=ascii(original), repaired=repaired):
                sentence = f"SQL {original} ready"
                content = json.dumps({
                    "annotated_sentence": f"<skill>SQL</skill> {repaired} ready"
                })
                prediction, audit = skill_spans.parse_response_with_reconstruction(content, sentence)
                self.assertEqual(prediction, exact)
                self.assertEqual(skill_spans.parse_stage3_with_annotation(content, sentence)[0], exact)
                self.assertEqual(audit, {
                    "status": "projected",
                    "replacements": [{"offset": 4, "source": original, "model": repaired}],
                })

    def test_stage3_rejects_unbounded_or_untagged_reconstruction(self) -> None:
        cases = [
            ("SQL \x95 ready", '"<skill>SQL</skill> • ready"'),
            ("SQL \x95 ready", "<skill>SQL</skill> • later"),
            ("Pyth\x92on \x95 ready", "<skill>Pyth'on</skill> • ready"),
            ("No skill \x95", "No skill •"),
            ("SQL \x95", "<skill>SQL •"),
            ("SQL �", "<skill>SQL</skill> •"),
            ("SQL \x95", "<skill>SQL</skill> bullet"),
        ]
        for sentence, annotated in cases:
            with self.subTest(sentence=ascii(sentence), annotated=annotated):
                with self.assertRaises((ValueError, TypeError)):
                    skill_spans.parse_stage3_with_annotation(json.dumps({"annotated_sentence": annotated}), sentence
                    )[0]

    def test_stage3_prompt_uses_inline_tags_and_one_field_json(self) -> None:
        prompts = core.build_prompts(
            {"idx": 1, "sentence": "Use SQL .", "query_decision": {"status": "negative", "spans": []}}, {"demonstrations": []}
        )
        self.assertIn("<skill>", prompts["stage3"])
        self.assertIn("annotated_sentence", prompts["stage3"])
        self.assertNotIn("\"start\"", prompts["stage3"])
        self.assertNotIn("\"end\"", prompts["stage3"])

    def test_consensus_history_and_error_retention(self) -> None:
        prompt = {"idx": 1, "sentence": "SQL"}
        prompt["query_decision"] = {"status": "accepted", "spans": [{"start": 0, "end": 3, "text": "SQL"}]}
        prompt["prompts"] = core.build_prompts(prompt, {"demonstrations": []})
        generation = {"temperature": 0, "max_tokens": 100}
        client = FakeClient()
        stages: list[str] = []
        result = AskQwen_trf.run_conversation(
            client, prompt, generation, on_stage=stages.append
        )
        self.assertEqual(result["prediction"]["spans"][0]["text"], "SQL")
        self.assertEqual(stages, ["stage2", "stage3"])
        self.assertEqual([len(history) for history in client.messages], [1, 3])
        self.assertEqual(client.call_parameters, [(0.0, 100)] * 2)
        self.assertEqual([message["role"] for message in client.messages[1]],
                         ["user", "assistant", "user"])
        malformed = FakeClient(responses=[
            "not JSON stage2",
            '{"annotated_sentence":"<skill>SQL</skill>"}',
        ])
        result = AskQwen_trf.run_conversation(malformed, prompt, generation)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["responses"]["stage1"]["source"], "self_annotation")
        self.assertEqual(result["responses"]["stage2"]["content"], "not JSON stage2")
        self.assertEqual(result["parsed"]["stage1"]["skills"], ["SQL"])
        self.assertIsNone(result["parsed"]["stage2"])
        self.assertEqual(result["prediction"]["spans"][0]["text"], "SQL")
        self.assertEqual(len(malformed.messages), 2)
        self.assertIn('Preliminary annotation: {"has_skill": true, "skills": ["SQL"]}', malformed.messages[1][0]["content"])
        self.assertEqual(malformed.messages[1][1]["content"], "not JSON stage2")
        bad_span = FakeClient(responses=[
            '{"trfs":[]}',
            '{"annotated_sentence":"<skill>SQL</skill> altered"}',
        ])
        result = AskQwen_trf.run_conversation(bad_span, prompt, generation)
        self.assertEqual(result["status"], "format_error")
        self.assertEqual(result["error"]["stage"], "stage3")
        self.assertIsNone(result["prediction"])
        self.assertIsNotNone(result["responses"]["stage3"])
        failing = FakeClient(fail_at=1)
        result = AskQwen_trf.run_conversation(failing, prompt, generation)
        self.assertEqual(result["status"], "request_error")
        self.assertEqual(result["error"]["stage"], "stage2")
        self.assertIsNone(result["prediction"])


class RankingTests(unittest.TestCase):
    def test_both_ranking_methods_require_all_reported_votes(self) -> None:
        for status in ("accepted", "negative"):
            for field in ("valid_votes", "has_skill_votes", "no_skill_votes"):
                for value in (-1, True, 2.0, "3", None, "missing"):
                    row = decision(1, "SQL", "hash", status=status)
                    counts = row["existence_consensus"]
                    if value == "missing":
                        counts.pop(field)
                    else:
                        counts[field] = value
                    message = f"idx=1 has invalid {field}"
                    with self.subTest(status=status, field=field, value=value):
                        with self.assertRaisesRegex(ValueError, message):
                            ranking.score_decision(row)
                        with self.assertRaisesRegex(ValueError, message):
                            ranking.score_span_sets(row, {"idx": 1}, "span_f1")

    def test_exact_ranking_requires_nonnegative_integer_votes(self) -> None:
        positive = decision(1, "SQL", "hash", exact_votes=3)
        negative = decision(2, "none", "hash", status="negative", existence_votes=4)
        self.assertEqual(ranking.score_decision(positive)["score"], 3)
        self.assertEqual(ranking.score_decision(negative)["score"], 4)
        for value in (-1, True, None):
            positive["accepted_span_details"][0]["exact_votes"] = value
            negative["existence_consensus"]["no_skill_votes"] = value
            with self.assertRaisesRegex(ValueError, "exact_votes"):
                ranking.score_decision(positive)
            with self.assertRaisesRegex(ValueError, "no_skill_votes"):
                ranking.score_decision(negative)

    def test_exact_votes_averages_all_accepted_spans(self) -> None:
        positive = decision(1, "SQL and Python", "hash", exact_votes=5)
        positive["accepted_span_details"].append({"exact_votes": 3, "accepted_by": "exact_vote"})
        self.assertEqual(ranking.score_decision(positive)["score"], 4.0)
        negative = decision(2, "none", "hash", status="negative", existence_votes=4)
        self.assertEqual(ranking.score_decision(negative)["score"], 4.0)

    def test_complete_span_set_f1_and_jaccard(self) -> None:
        positive = decision(1, "SQL", "hash")
        audit = {
            "idx": 1, "sentence": "SQL", "status": "accepted",
            "valid_sample_indexes": [0, 1, 2, 3, 4],
            "sample_label_ids": {
                str(index): (["span:1:0:3"] if index < 3 else
                             ["span:1:0:3", "span:1:4:10"])
                for index in range(5)
            },
        }
        f1 = ranking.score_span_sets(positive, audit, "span_f1")
        jaccard = ranking.score_span_sets(positive, audit, "span_jaccard")
        self.assertAlmostEqual(f1["score"], (3 + 2 * 2 / 3) / 5)
        self.assertAlmostEqual(jaccard["score"], 0.8)
        self.assertEqual(len(f1["per_sample"]), 5)
        self.assertEqual(f1["ranking_rule"], "span_f1")
        positive["existence_consensus"]["invalid_votes"] = 1
        for original in (f1, jaccard):
            rule = original["ranking_rule"]
            measured = ranking.score_span_sets(positive, audit, rule)
            self.assertEqual(measured, {**original, "invalid_votes": 1})
            self.assertEqual(measured["formula"], f"sum(valid_sample_to_final_{rule}) / valid_votes")
        audit["sample_label_ids"]["0"] = []
        self.assertAlmostEqual(
            ranking.score_span_sets(positive, audit, "span_f1")["score"],
            (2 + 2 * 2 / 3) / 5,
        )
        audit["sample_label_ids"]["0"] = ["duplicate", "duplicate"]
        with self.assertRaisesRegex(ValueError, "invalid labels"):
            ranking.score_span_sets(positive, audit, "span_f1")
        audit["sample_label_ids"].pop("0")
        with self.assertRaisesRegex(ValueError, "sample indexes"):
            ranking.score_span_sets(positive, audit, "span_jaccard")

    def test_negative_empty_sets_and_audit_alignment(self) -> None:
        negative = decision(2, "none", "hash", status="negative", existence_votes=4)
        audit = {
            "idx": 2, "sentence": "none", "status": "negative",
            "valid_sample_indexes": [0, 1, 2, 3, 4],
            "sample_label_ids": {str(index): [] if index < 4 else ["extra"]
                                 for index in range(5)},
        }
        for rule in ("span_f1", "span_jaccard"):
            self.assertEqual(ranking.score_span_sets(negative, audit, rule)["score"], 0.8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.jsonl"
            path.write_text(json.dumps(audit) + "\n", encoding="utf-8")
            self.assertEqual(
                ranking.load_span_scores(path, {2: negative}, "span_f1")[2]["score"], 0.8
            )
            path.write_text(json.dumps(audit) + "\n" + json.dumps(audit) + "\n",
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate idx"):
                ranking.load_span_scores(path, {2: negative}, "span_f1")
            path.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cover every"):
                ranking.load_span_scores(path, {2: negative}, "span_f1")

    def test_span_ties_use_valid_count_before_similarity_only_in_reranking(self) -> None:
        query = {"idx": 99, "sentence": "query"}
        # The highest-scoring candidate outside the nearest five must stay out.
        rows = [(1, .99, .8, 5), (2, .95, 1., 3), (3, .80, 1., 4),
                (4, .85, 1., 4), (5, .85, 1., 4), (6, .75, 1., 5)]
        for rule in ("span_f1", "span_jaccard", "exact_votes"):
            inputs = {
                "demos": [
                    {"idx": i, "sentence": str(i), "status": "accepted",
                     "score_source": {"ranking_rule": rule, "score": score, "valid_votes": valid}}
                    for i, _, score, valid in reversed(rows)
                ],
                "demo_vectors": {i: (sim, (1 - sim ** 2) ** .5) for i, sim, _, _ in rows},
                "query_vectors": {99: (1., 0.)},
                "same_dataset": False,
            }
            nearest, selected = ranking.rank_examples(query, inputs, neighbors=5, examples=5)
            self.assertEqual([item["idx"] for item in nearest], [1, 2, 4, 5, 3])
            expected = [2, 4, 5, 3, 1] if rule == "exact_votes" else [4, 5, 3, 2, 1]
            self.assertEqual([item["idx"] for item in selected], expected)

    def test_equal_span_means_tie_across_different_sample_counts(self) -> None:
        for rule, labels in (("span_f1", ["a", "b", "c"]), ("span_jaccard", list("abcde"))):
            final = labels[:-1]
            for valid in (3, 5):
                row = {"idx": 1, "status": "accepted",
                       "existence_consensus": {"valid_votes": valid, "invalid_votes": 5 - valid,
                                               "has_skill_votes": valid, "no_skill_votes": 0},
                       "accepted_span_details": [{"label_id": key} for key in final]}
                audit = {"idx": 1, "valid_sample_indexes": list(range(valid)),
                         "sample_label_ids": {str(i): labels for i in range(valid)}}
                self.assertEqual(ranking.score_span_sets(row, audit, rule)["score"], .8)

    def test_nearest_then_score_similarity_and_idx(self) -> None:
        inputs = {
            "demos": [
                {"idx": idx, "sentence": str(idx), "status": "accepted",
                 "score_source": {"score": score}}
                for idx, score in ((5, 4), (3, 5), (2, 4), (4, 5))
            ],
            "demo_vectors": {5: (1.0, 0.0), 3: (0.8, 0.6),
                             2: (1.0, 0.0), 4: (0.1, 0.995)},
            "query_vectors": {99: (1.0, 0.0)},
            "same_dataset": False,
        }
        nearest, selected = ranking.rank_examples(
            {"idx": 99, "sentence": "query"}, inputs, neighbors=3, examples=3
        )
        self.assertEqual([item["idx"] for item in nearest], [2, 5, 3])
        self.assertEqual([item["idx"] for item in selected], [3, 2, 5])
        self.assertEqual([item["idx"] for item in ranking.rank_examples(
            {"idx": 99, "sentence": "query"}, inputs, neighbors=50, examples=16
        )[1]], [3, 4, 2, 5])


class AskQwenTrfTests(unittest.TestCase):
    def test_credentials_and_client_settings(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "DASHSCOPE_API_KEY"):
                qwen_runtime.require_credentials()
        with patch.dict("os.environ", {
            "DASHSCOPE_API_KEY": "test-key",
            "DASHSCOPE_BASE_URL": "https://example.invalid",
        }, clear=True):
            self.assertEqual(
                qwen_runtime.require_credentials(),
                ("test-key", "https://example.invalid"),
            )
        captured: dict = {}
        def fake_factory(**kwargs):
            captured.update(kwargs)
            return object()
        client = qwen_runtime.create_client(
            api_key="test-key", base_url="https://example.invalid",
            model={"name": "qwen-test", "enable_thinking": False,
                   "structured_output": True},
            generation={"timeout_seconds": 12, "max_retries": 2},
            client_factory=fake_factory,
        )
        self.assertIsNotNone(client)
        self.assertEqual(captured["api_key"], "test-key")
        settings = captured["settings"]
        self.assertEqual(settings.chat_model, "qwen-test")
        self.assertEqual(settings.base_url, "https://example.invalid")
        self.assertFalse(settings.enable_thinking)
        self.assertTrue(settings.structured_output)
        self.assertEqual(settings.timeout_seconds, 12)
        self.assertEqual(settings.max_retries, 2)


class TrfRunTests(unittest.TestCase):
    def args(self, *extra: str):
        return runner.parse_args([*REQUIRED_CLI, *extra])

    def make_unattempted_run(self, args) -> None:
        def interrupted_client(**_):
            raise RuntimeError("simulated client setup interruption")

        with self.assertRaisesRegex(RuntimeError, "simulated client setup interruption"):
            runner.run(args, client_factory=interrupted_client)

    def test_split_records_have_exclusive_fields_and_idx_order(self) -> None:
        def record(idx: int) -> dict:
            return {
                "idx": idx, "sentence": f"sentence {idx}",
                "prompts": {"stage1": "one", "stage2": "two", "stage3": "three"},
                "retrieval": {"nearest": [], "demonstrations": []},
                "status": "complete", "error": None,
                "responses": dict.fromkeys(STAGES),
                "parsed": dict.fromkeys(STAGES),
                "prediction": {"has_skill": False, "spans": []},
            }
        split = inference_outputs.split_result_records(
            [record(2), record(1)], created_at_by_idx={1: "time-1", 2: "time-2"}
        )
        self.assertEqual(list(split), [
            "predictions.jsonl", "prompts.jsonl", "statuses.jsonl", "process.jsonl"
        ])
        for rows in split.values():
            self.assertEqual([row["idx"] for row in rows], [1, 2])
        self.assertEqual(set(split["predictions.jsonl"][0]),
                         {"idx", "sentence", "prediction"})
        self.assertEqual(set(split["prompts.jsonl"][0]), {"idx", "prompts"})
        self.assertEqual(set(split["statuses.jsonl"][0]),
                         {"idx", "status", "error"})
        self.assertEqual(set(split["process.jsonl"][0]), {
            "idx", "retrieval", "responses", "parsed", "created_at"
        })
        self.assertEqual(split["process.jsonl"][0]["created_at"], "time-1")
        with self.assertRaisesRegex(ValueError, "duplicate idx"):
            inference_outputs.split_result_records([record(1), record(1)])

    def test_pending_results_keep_all_query_indexes_aligned(self) -> None:
        prompts = [
            {"idx": idx, "sentence": f"sentence {idx}",
             "prompts": {stage: stage for stage in STAGES},
             "retrieval": {"nearest": [], "demonstrations": []}}
            for idx in (1, 2)
        ]
        attempt = {
            "idx": 1, "status": "complete", "error": None,
            "responses": dict.fromkeys(STAGES),
            "parsed": dict.fromkeys(STAGES),
            "prediction": {"has_skill": False, "spans": []},
            "created_at": "time-1",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = inference_outputs.write_result_artifacts(root, prompts, [attempt], {1: attempt}, manifest={"branch": "trf"})
            self.assertEqual(summary["statuses"], {"complete": 1, "pending": 1})
            for name in inference_outputs.RESULT_FILE_NAMES:
                self.assertEqual([row["idx"] for row in read_jsonl(root / name)], [1, 2])
            self.assertEqual(read_jsonl(root / "statuses.jsonl")[1]["status"], "pending")
            self.assertIsNone(read_jsonl(root / "predictions.jsonl")[1]["prediction"])

    def make_fixture(self, root: Path) -> None:
        demos = [
            {"idx": 1, "sentence": "SQL"},
            {"idx": 2, "sentence": "No skill"},
            {"idx": 3, "sentence": "Unsolved"},
        ]
        source = root / FIXTURE_PATHS["demo_input"]
        write_json(source, demos)
        digest = sha256_file(source)
        decisions = [
            decision(1, "SQL", digest),
            decision(2, "No skill", digest, status="negative"),
            {"idx": 3, "sentence": "Unsolved", "source_sha256": digest,
             "status": "unsolved"},
        ]
        decision_path = root / FIXTURE_PATHS["decisions"]

        decision_path.parent.mkdir(parents=True, exist_ok=True)
        decision_path.write_text("\n".join(json.dumps(item) for item in decisions) + "\n")
        audit_path = decision_path.parent.parent / "aggregated/uncertainty_audit.jsonl"
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        audits = [
            {"idx": item["idx"], "sentence": item["sentence"],
             "status": item["status"], "valid_sample_indexes": list(range(5)),
             "sample_label_ids": {
                 str(index): ([item["accepted_span_details"][0]["label_id"]]
                              if item["status"] == "accepted" else [])
                 for index in range(5)
             }}
            for item in decisions if item["status"] in {"accepted", "negative"}
        ]
        audits.append({"idx": 3, "sentence": "Unsolved", "status": "unsolved"})
        audit_path.write_text("\n".join(json.dumps(item) for item in audits) + "\n")
        publish_decisions(decision_path, audit_path)
        write_json(root / FIXTURE_PATHS["query_input"], [
            {"idx": 1, "sentence": "SQL", "label": "SECRET GOLD"}
        ])
        write_json(root / FIXTURE_PATHS["trf_input"], {"mode": "trf", "trfs": [
            {"rank": 1, "word": "sql"}, {"rank": 2, "word": "skill"}
        ]})
        write_pickle(root / FIXTURE_PATHS["demo_embeddings"], {
            1: [1.0, 0.0], 2: [0.0, 1.0], 3: [1.0, 0.0]
        })
        write_pickle(root / FIXTURE_PATHS["query_embeddings"], {1: [1.0, 0.0]})
        write_pickle(root / FIXTURE_PATHS["trf_embeddings"], {
            "sql": [1.0, 0.0], "skill": [0.0, 1.0]
        })
        trf_metadata(root / FIXTURE_PATHS["trf_input"], root / FIXTURE_PATHS["trf_embeddings"], decision_path)
        cfg = load_config(PROJECT_ROOT / "config/self_annotator_qwen.json")
        cfg["model"]["name"] = "qwen-test"
        cfg["generation"].update(max_tokens=128, timeout_seconds=1, max_retries=1)
        cfg["provider"]["name"] = "qwen"
        cfg.pop("aggregation")
        write_json(root / "config/self_annotator_qwen.json", cfg)

    def test_input_paths_required_and_embedding_match_can_be_overridden(self) -> None:
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            runner.parse_args(["--run-id", "missing-inputs"])
        old_option_error = io.StringIO()
        with patch("sys.stderr", old_option_error), self.assertRaises(SystemExit):
            self.args("--run-id", "old-option", "--dry-run")
        self.assertIn("unrecognized arguments: --dry-run", old_option_error.getvalue())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            expected = root / FIXTURE_PATHS["query_embeddings"]
            alternate = expected.with_name("alternate.pkl")
            expected.rename(alternate)
            with patch.object(runner, "PROJECT_ROOT", root), patch.dict("os.environ", {
                "DASHSCOPE_API_KEY": "test", "DASHSCOPE_BASE_URL": "https://example.invalid"
            }):
                args = self.args("--run-id", "missing-match")
                with self.assertRaisesRegex(FileNotFoundError, "No matching test embedding"):
                    runner.run(args)
                self.assertFalse((root / "output/trf_inference/missing-match").exists())
                override = self.args(
                    "--run-id", "custom-match",
                    "--query-embeddings", str(alternate),
                )
                result = runner.run(override, client_factory=lambda **_: FakeClient())
                self.assertEqual(result["statuses"], {"complete": 1})
                manifest = json.loads(
                    (root / "output/trf_inference/custom-match/manifest.json").read_text()
                )
                self.assertEqual(
                    Path(manifest["settings"]["inputs"]["query_embeddings"]["path"]),
                    alternate.resolve(),
                )

    def test_reserved_skill_tags_in_query_fail_before_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            write_json(root / FIXTURE_PATHS["query_input"], [
                {"idx": 1, "sentence": "<skill>SQL</skill>"}
            ])
            with patch.object(runner, "PROJECT_ROOT", root), patch.dict("os.environ", {
                "DASHSCOPE_API_KEY": "test", "DASHSCOPE_BASE_URL": "https://example.invalid"
            }):
                args = self.args("--run-id", "reserved")
                with self.assertRaisesRegex(ValueError, "reserved Skill tag"):
                    runner.run(args)
            self.assertFalse((root / "output/trf_inference/reserved").exists())

    def test_ranking_rules_audit_and_resume_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            with patch.object(runner, "PROJECT_ROOT", root), patch.dict("os.environ", {
                "DASHSCOPE_API_KEY": "test", "DASHSCOPE_BASE_URL": "https://example.invalid"
            }):
                for rule in ("exact_votes", "span_f1", "span_jaccard"):
                    run_id = f"ranking-{rule}"
                    result = runner.run(self.args(
                        "--run-id", run_id, "--ranking-rule", rule
                    ), client_factory=lambda **_: FakeClient())
                    self.assertEqual(result["statuses"], {"complete": 1})
                    run_root = root / "output/trf_inference" / run_id
                    manifest = json.loads((run_root / "manifest.json").read_text())
                    self.assertEqual(
                        manifest["settings"]["retrieval"]["ranking_rule"], rule
                    )
                    process = read_jsonl(run_root / "process.jsonl")[0]
                    self.assertEqual(
                        process["retrieval"]["nearest"][0]["consistency"]["ranking_rule"],
                        rule,
                    )
                    if rule == "exact_votes":
                        self.assertNotIn("uncertainty_audit", manifest["settings"]["inputs"])
                    else:
                        self.assertIn("uncertainty_audit", manifest["settings"]["inputs"])
                with self.assertRaisesRegex(ValueError, "settings differ"):
                    runner.run(self.args(
                        "--run-id", "ranking-span_f1", "--ranking-rule", "span_jaccard",
                        "--resume"
                    ))

    def test_old_schema_cannot_resume(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            with patch.object(runner, "PROJECT_ROOT", root), patch.dict("os.environ", {
                "DASHSCOPE_API_KEY": "test", "DASHSCOPE_BASE_URL": "https://example.invalid"
            }):
                runner.run(self.args("--run-id", "legacy"),
                           client_factory=lambda **_: FakeClient())
                manifest_path = root / "output/trf_inference/legacy/manifest.json"
                manifest = json.loads(manifest_path.read_text())
                manifest["schema_version"] = 1
                write_json(manifest_path, manifest)
                before = manifest_path.read_bytes()
                with self.assertRaisesRegex(ValueError, "new run-id"):
                    runner.run(self.args("--run-id", "legacy", "--resume"))
                self.assertEqual(manifest_path.read_bytes(), before)

    def test_interrupted_run_resumes_and_pending_rows_align(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            with patch.object(runner, "PROJECT_ROOT", root), patch.dict("os.environ", {
                "DASHSCOPE_API_KEY": "test", "DASHSCOPE_BASE_URL": "https://example.invalid"
            }):
                self.make_unattempted_run(self.args("--run-id", "fixture"))
                run_root = root / "output/trf_inference/fixture"
                prompts = json.loads((run_root / "prompts/records.json").read_text())
                summary = inference_outputs.write_result_artifacts(run_root, prompts, [], {}, manifest={"branch": "trf"})
                self.assertEqual(summary["statuses"], {"pending": 1})
                prediction = read_jsonl(run_root / "predictions.jsonl")[0]
                prompt = read_jsonl(run_root / "prompts.jsonl")[0]
                status = read_jsonl(run_root / "statuses.jsonl")[0]
                process = read_jsonl(run_root / "process.jsonl")[0]
                self.assertEqual({row["idx"] for row in
                                  (prediction, prompt, status, process)}, {1})
                self.assertEqual(status, {"idx": 1, "status": "pending", "error": None})
                self.assertIsNone(prediction["prediction"])
                self.assertIsNone(process["responses"]["stage1"])
                self.assertIsNone(process["created_at"])
                self.assertNotIn("SECRET GOLD", json.dumps(
                    [prediction, prompt, status, process]
                ))
                (run_root / "statuses.jsonl").write_text(
                    '{"idx":1,"status":"dry_run","error":null}\n', encoding="utf-8"
                )
                online = self.args("--run-id", "fixture", "--resume")
                client = FakeClient()
                events: list[str] = []
                result = runner.run(online, client_factory=lambda **_: client,
                                    progress=events.append)
                self.assertEqual(result["statuses"], {"complete": 1})
                self.assertEqual(len(client.messages), 2)
                self.assertFalse(any("Stage 1/3" in event for event in events))
                self.assertTrue(any("Stage 2/3" in event for event in events))
                self.assertEqual(result["usage_all_attempts"]["total_tokens"], 10)
                self.assertEqual(
                    read_jsonl(run_root / "predictions.jsonl")[0]["prediction"],
                    {"has_skill": True,
                     "spans": [{"text": "SQL", "start": 0, "end": 3}]},
                )
                runner.run(online, client_factory=lambda **_: self.fail("should skip"))
                mismatch = self.args(
                    "--run-id", "fixture", "--resume", "--neighbors", "1"
                )
                with self.assertRaisesRegex(ValueError, "differ"):
                    runner.run(mismatch, client_factory=lambda **_: self.fail("network"))
                with patch.object(
                    runner, "require_credentials",
                    side_effect=AssertionError("already complete must not read credentials"),
                ):
                    runner.run(online, client_factory=lambda **_: self.fail("should skip"))

    def test_same_run_id_preserves_results_after_input_change(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            with patch.object(runner, "PROJECT_ROOT", root), patch.dict("os.environ", {
                "DASHSCOPE_API_KEY": "test", "DASHSCOPE_BASE_URL": "https://example.invalid"
            }):
                args = self.args("--run-id", "repeat")
                runner.run(args, client_factory=lambda **_: FakeClient())
                run_root = root / "output/trf_inference/repeat"
                before = {p: p.read_bytes() for p in run_root.rglob("*") if p.is_file()}
                write_json(root / FIXTURE_PATHS["query_input"], [{"idx": 1, "sentence": "SQL!"}])
                with self.assertRaises(FileExistsError):
                    runner.run(args)
                with self.assertRaisesRegex(ValueError, "new run-id"):
                    runner.run(self.args("--run-id", "repeat", "--resume"))
                self.assertEqual(before, {p: p.read_bytes() for p in run_root.rglob("*") if p.is_file()})

    def test_resume_compares_query_content_independent_of_input_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            alternate = root / "data/raw/alternate_query.json"
            alternate.write_bytes((root / FIXTURE_PATHS["query_input"]).read_bytes())
            with patch.object(runner, "PROJECT_ROOT", root), patch.dict("os.environ", {
                "DASHSCOPE_API_KEY": "test", "DASHSCOPE_BASE_URL": "https://example.invalid"
            }):
                self.make_unattempted_run(self.args("--run-id", "same-prompts"))
                moved = self.args(
                    "--run-id", "same-prompts", "--resume",
                    "--test-set", str(alternate),
                    "--query-embeddings", FIXTURE_PATHS["query_embeddings"],
                )
                result = runner.run(moved, client_factory=lambda **_: FakeClient())
                self.assertEqual(result["statuses"], {"complete": 1})
                write_json(alternate, [{"idx": 1, "sentence": "SQL!"}])
                with self.assertRaisesRegex(ValueError, "Resume queries or retrieval evidence differ"):
                    runner.run(moved)

    def test_historical_preview_artifacts_are_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            preview_root = root / "output/trf_inference/.dry_run_previews/preview"
            preview_root.mkdir(parents=True)
            marker = preview_root / "historical-preview.txt"
            marker.write_text("original preview", encoding="utf-8")
            with patch.object(runner, "PROJECT_ROOT", root), patch.dict("os.environ", {
                "DASHSCOPE_API_KEY": "test", "DASHSCOPE_BASE_URL": "https://example.invalid"
            }):
                runner.run(self.args("--run-id", "preview"),
                           client_factory=lambda **_: FakeClient())
            self.assertEqual(marker.read_text(encoding="utf-8"), "original preview")
            self.assertEqual(list(preview_root.iterdir()), [marker])

    def test_new_online_run_requires_credentials_before_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            with patch.object(runner, "PROJECT_ROOT", root), patch.dict(
                "os.environ", {}, clear=True
            ):
                with self.assertRaisesRegex(ValueError, "DASHSCOPE_API_KEY"):
                    runner.run(self.args("--run-id", "no-credentials"))
            self.assertFalse((root / "output/trf_inference/no-credentials").exists())

    def test_failed_stage_is_persisted_and_resume_retries_full_conversation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            with patch.object(runner, "PROJECT_ROOT", root), patch.dict("os.environ", {
                "DASHSCOPE_API_KEY": "test", "DASHSCOPE_BASE_URL": "https://example.invalid"
            }):
                args = self.args("--run-id", "failure", "--limit", "1")
                invalid = FakeClient(responses=[
                    '{"trfs":["sql"]}',
                    '{"annotated_sentence":"<skill>SQL</skill> altered"}',
                ])
                first = runner.run(args, client_factory=lambda **_: invalid)
                self.assertEqual(first["statuses"], {"format_error": 1})
                run_root = root / "output/trf_inference/failure"
                failed_status = read_jsonl(run_root / "statuses.jsonl")[0]
                failed_process = read_jsonl(run_root / "process.jsonl")[0]
                failed_prediction = read_jsonl(run_root / "predictions.jsonl")[0]
                self.assertEqual(failed_status["status"], "format_error")
                self.assertEqual(failed_status["error"]["stage"], "stage3")
                self.assertIsNone(failed_prediction["prediction"])
                self.assertIn("altered", failed_process["responses"]["stage3"]["content"])
                self.assertEqual(
                    json.loads((run_root / "manifest.json").read_text())["status"],
                    "completed_with_errors",
                )
                resumed = self.args("--run-id", "failure", "--limit", "1", "--resume")
                retry = FakeClient()
                second = runner.run(resumed, client_factory=lambda **_: retry)
                self.assertEqual(second["statuses"], {"complete": 1})
                self.assertEqual([len(history) for history in retry.messages], [1, 3])
                self.assertEqual(second["attempt_records"], 2)
                self.assertEqual(second["usage_all_attempts"]["total_tokens"], 20)
                self.assertEqual(len(read_jsonl(run_root / "attempts.jsonl")), 2)
                self.assertEqual(
                    read_jsonl(run_root / "statuses.jsonl")[0]["status"], "complete"
                )
                self.assertIsNotNone(
                    read_jsonl(run_root / "predictions.jsonl")[0]["prediction"]
                )

    def test_mojibake_recovery_keeps_source_offsets_and_process_audit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            write_json(root / FIXTURE_PATHS["query_input"], [
                {"idx": 1, "sentence": "Use SQL \x95 now"}
            ])
            annotated = json.dumps({
                "annotated_sentence": "Use <skill>SQL</skill> • now"
            })
            client = FakeClient(responses=["stage2 text", annotated])
            with patch.object(runner, "PROJECT_ROOT", root), patch.dict("os.environ", {
                "DASHSCOPE_API_KEY": "test", "DASHSCOPE_BASE_URL": "https://example.invalid"
            }):
                result = runner.run(
                    self.args("--run-id", "mojibake-recovery", "--limit", "1",
                              "--query-decisions", str(publish_targets(root / FIXTURE_PATHS["query_input"]))),
                    client_factory=lambda **_: client,
                )
            self.assertEqual(result["statuses"], {"complete": 1})
            run_root = root / "output/trf_inference/mojibake-recovery"
            prediction = read_jsonl(run_root / "predictions.jsonl")[0]["prediction"]
            self.assertEqual(prediction, {
                "has_skill": True, "spans": [{"text": "SQL", "start": 4, "end": 7}]
            })
            process = read_jsonl(run_root / "process.jsonl")[0]
            self.assertEqual(process["responses"]["stage3"]["content"], annotated)
            self.assertEqual(process["parsed"]["stage1"]["skills"], ["SQL"])
            self.assertIsNone(process["parsed"]["stage2"])
            self.assertEqual(process["parsed"]["stage3"]["reconstruction"], {
                "status": "projected",
                "replacements": [{"offset": 8, "source": "\x95", "model": "•"}],
            })
            manifest_path = run_root / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertTrue({"schema_version", "parser_version"}.isdisjoint(manifest))
            manifest["parser_version"] = "older-parser"
            write_json(manifest_path, manifest)
            with patch.object(runner, "PROJECT_ROOT", root):
                with self.assertRaisesRegex(ValueError, "Incompatible inference run"):
                    runner.run(self.args(
                        "--run-id", "mojibake-recovery", "--limit", "1", "--resume"
                    ))

    def test_request_failure_retains_prior_response_in_split_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            with patch.object(runner, "PROJECT_ROOT", root), patch.dict("os.environ", {
                "DASHSCOPE_API_KEY": "test", "DASHSCOPE_BASE_URL": "https://example.invalid"
            }):
                result = runner.run(
                    self.args("--run-id", "request-failure", "--limit", "1"),
                    client_factory=lambda **_: FakeClient(fail_at=1),
                )
            run_root = root / "output/trf_inference/request-failure"
            self.assertEqual(result["statuses"], {"request_error": 1})
            self.assertIsNone(read_jsonl(run_root / "predictions.jsonl")[0]["prediction"])
            status = read_jsonl(run_root / "statuses.jsonl")[0]
            process = read_jsonl(run_root / "process.jsonl")[0]
            self.assertEqual(status["error"]["stage"], "stage2")
            self.assertEqual(process["responses"]["stage1"]["source"], "self_annotation")
            self.assertIsNone(process["responses"]["stage2"])

    def test_concurrent_inference_writes_in_completion_order_and_resumes_serially(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            write_json(root / FIXTURE_PATHS["query_input"], [
                {"idx": 1, "sentence": "SQL"}, {"idx": 2, "sentence": "Python"},
                {"idx": 3, "sentence": "SQL failed"},
            ])
            write_pickle(root / FIXTURE_PATHS["query_embeddings"],
                         {i: [1., 0.] for i in (1, 2, 3)})
            caller, released = get_ident(), Event()
            append = runner.append_jsonl

            def save(path, row):
                self.assertEqual(get_ident(), caller)
                append(path, row)
                if row["idx"] == 2:
                    released.set()

            class Client:
                def __init__(self, **kwargs):
                    self.owner = get_ident()

                def chat(self, messages, **kwargs):
                    assert get_ident() == self.owner
                    sentence = json.loads(messages[0]["content"].split("Target sentence: ")[1].splitlines()[0])
                    if sentence == "SQL":
                        assert released.wait(5)
                    if sentence == "SQL failed":
                        raise TimeoutError("fake-secret")
                    if len(messages) > 1:
                        assert sentence in messages[1]["content"]
                    response = {
                        1: {"trfs": [sentence]},
                        3: {"annotated_sentence": f"<skill>{sentence}</skill>"},
                    }[len(messages)]
                    return {"content": json.dumps(response), "usage": {"total_tokens": 5}}

            with patch.object(runner, "PROJECT_ROOT", root), patch.object(
                runner, "require_credentials", return_value=("fake-secret", "https://invalid.local")
            ), patch.object(runner, "append_jsonl", save):
                argv = ["--run-id", "parallel", "--query-decisions",
                        str(publish_targets(root / FIXTURE_PATHS["query_input"]))]
                result = runner.run(self.args(*argv, "--workers", "2"), client_factory=Client)
                path = Path(result["run_root"])
                self.assertEqual(result["statuses"], {"complete": 2, "request_error": 1})
                self.assertEqual(read_jsonl(path / "attempts.jsonl")[0]["idx"], 2)
                self.assertNotIn("fake-secret", (path / "attempts.jsonl").read_text())
                for name in inference_outputs.RESULT_FILE_NAMES:
                    self.assertEqual([r["idx"] for r in read_jsonl(path / name)], [1, 2, 3])
                manifest = json.loads((path / "manifest.json").read_text())
                self.assertNotIn("workers", manifest["settings"])
                stats = manifest.pop("performance")
                self.assertEqual((stats["workers"], stats["completed_tasks"],
                                  stats["failed_tasks"], stats["total_tokens"]), (2, 2, 1, 20))
                # A pre-concurrency manifest has no performance block.
                write_json(path / "manifest.json", manifest)
                retry = FakeClient()
                retry.responses[-1] = '{"annotated_sentence":"<skill>SQL</skill> failed"}'
                resumed = runner.run(self.args(*argv, "--resume"), client_factory=lambda **_: retry)
                self.assertEqual(resumed["statuses"], {"complete": 3})
                self.assertEqual(resumed["usage_all_attempts"]["total_tokens"], 30)
                self.assertEqual(len(retry.messages), 2)
                stats = json.loads((path / "manifest.json").read_text())["performance"]
                self.assertEqual((stats["workers"], stats["completed_tasks"]), (1, 1))

    def test_workers_validation_and_powershell_forwarding(self):
        for value in ("0", "-1", "1.5"):
            with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                self.args("--run-id", "invalid", "--workers", value)
        shell = shutil.which("pwsh") or shutil.which("powershell")
        if not shell:
            self.skipTest("PowerShell unavailable")
        with tempfile.TemporaryDirectory() as directory:
            capture = Path(directory) / "capture.ps1"
            capture.write_text("$args | ConvertTo-Json -Compress\n$global:LASTEXITCODE = 0\n")
            script = PROJECT_ROOT / "scripts/trf_inference/run.ps1"
            result = subprocess.run([
                shell, "-NoProfile", "-NonInteractive", "-File", str(script), "-RunId", "test",
                "-ExampleSet", "a", "-TestSet", "b", "-Decisions", "c", "-TrfInput", "d",
                "-TrfEmbeddings", "e", "-Workers", "4", "-PythonExecutable", str(capture),
            ], capture_output=True, text=True, check=True)
            self.assertEqual(runner.parse_args(json.loads(result.stdout)[1:]).workers, 4)

    def test_cli_progress_uses_stderr_and_keeps_stdout_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_fixture(root)
            out, err = io.StringIO(), io.StringIO()
            with patch.object(runner, "PROJECT_ROOT", root), patch.dict("os.environ", {
                "DASHSCOPE_API_KEY": "test", "DASHSCOPE_BASE_URL": "https://example.invalid"
            }), patch.object(runner, "create_client", side_effect=lambda **_: FakeClient()), \
                    patch("sys.stdout", out), patch("sys.stderr", err):
                exit_code = runner.main([
                    *REQUIRED_CLI, "--run-id", "cli-progress", "--limit", "1"
                ])
            self.assertEqual(exit_code, 0)
            self.assertEqual(json.loads(out.getvalue())["statuses"], {"complete": 1})
            self.assertIn("Prompts/retrieval 1/1", err.getvalue())
            self.assertIn("Run finished", err.getvalue())
            out, err = io.StringIO(), io.StringIO()
            with patch.object(runner, "PROJECT_ROOT", root), patch.dict("os.environ", {
                "DASHSCOPE_API_KEY": "test", "DASHSCOPE_BASE_URL": "https://example.invalid"
            }), patch.object(runner, "create_client", side_effect=lambda **_: FakeClient()), \
                    patch("sys.stdout", out), patch("sys.stderr", err):
                exit_code = runner.main([
                    *REQUIRED_CLI, "--run-id", "cli-quiet", "--limit", "1",
                    "--no-progress",
                ])
            self.assertEqual(exit_code, 0)
            self.assertEqual(err.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
