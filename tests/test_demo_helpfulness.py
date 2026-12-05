"""Offline retrieval parity, shared snapshots, and fake-client helpfulness tests."""

from __future__ import annotations

import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.io_utils import load_json, read_jsonl  # noqa: E402
from demo_retrieval import core as retrieval_core, snapshot  # noqa: E402
from demo_retrieval.cli import auto_decisions_path, raw_paths  # noqa: E402
from demo_retrieval.runtime import resolve_retrieval  # noqa: E402
from helpfulness_inference import core as helpful_core, runner as helpful_runner  # noqa: E402
from helpfulness_inference.AskQwen_helpfulness import run_conversation  # noqa: E402
from trf_inference import core as trf_core, runner as trf_runner  # noqa: E402


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class FakeClient:
    def __init__(self, responses: list[str], fail_at: int | None = None) -> None:
        self.responses = responses
        self.fail_at = fail_at
        self.histories: list[list[dict[str, str]]] = []
        self.call_parameters: list[tuple[float, int]] = []

    def chat(self, messages, *, temperature, max_tokens):
        self.histories.append([dict(message) for message in messages])
        self.call_parameters.append((temperature, max_tokens))
        number = len(self.histories)
        if number == self.fail_at:
            raise RuntimeError("fake request failed")
        return {
            "content": self.responses[number - 1], "response_id": f"fake-{number}",
            "finish_reason": "stop", "attempts": 1, "latency_ms": 1,
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        }


class SharedRetrievalTests(unittest.TestCase):
    def make_fixture(self, root: Path) -> dict[str, Path]:
        demo = root / "demos.json"
        query = root / "queries.json"
        decisions = root / "decisions.jsonl"
        demo_vectors = root / "demos.pkl"
        query_vectors = root / "queries.pkl"
        write_json(demo, [
            {"idx": 1, "sentence": "SQL and SQL"},
            {"idx": 2, "sentence": "No explicit skill"},
            {"idx": 3, "sentence": "Unsolved"},
        ])
        write_json(query, [{"idx": 1, "sentence": "Use SQL"}])
        positive = {
            "idx": 1, "sentence": "SQL and SQL", "status": "accepted", "has_skill": 1,
            "accepted_span_details": [
                {"label_id": "a", "start": 0, "end": 3, "text": "SQL",
                 "exact_votes": 5, "sample_indexes": [0, 1, 2, 3, 4]},
                {"label_id": "b", "start": 8, "end": 11, "text": "SQL",
                 "exact_votes": 5, "sample_indexes": [0, 1, 2, 3, 4]},
            ],
            "existence_consensus": {"valid_votes": 5, "invalid_votes": 0,
                                    "has_skill_votes": 5, "no_skill_votes": 0},
        }
        negative = {
            "idx": 2, "sentence": "No explicit skill", "status": "negative", "has_skill": 0,
            "accepted_span_details": [],
            "existence_consensus": {"valid_votes": 5, "invalid_votes": 0,
                                    "has_skill_votes": 0, "no_skill_votes": 5},
        }
        write_json(decisions, [positive, negative, {
            "idx": 3, "sentence": "Unsolved", "status": "unsolved"
        }])
        # The production source is JSONL; keep this fixture in that format.
        decisions.write_text("".join(json.dumps(row) + "\n" for row in load_json(decisions)))
        demo_vectors.write_bytes(pickle.dumps({1: [2.0, 0.0], 2: [0.0, 2.0], 3: [1.0, 1.0]}))
        query_vectors.write_bytes(pickle.dumps({1: [3.0, 0.0]}))
        write_json(root / "config/self_annotator_qwen.json", {
            "model": {"name": "qwen-fake"},
            "generation": {"max_tokens": 128, "timeout_seconds": 1, "max_retries": 1},
            "provider": {"name": "fake"},
        })
        return {"demo_input": demo, "query_input": query, "decisions": decisions,
                "demo_embeddings": demo_vectors, "query_embeddings": query_vectors}

    def test_actual_three_rule_baseline(self) -> None:
        base = {key: PROJECT_ROOT / value for key, value in {
            "demo_input": "data/raw/skill_sentences.json",
            "query_input": "data/raw/synthetic_jd_sentences_100.json",
            "decisions": "output/self_annotator/extractor-1031/selected/decisions.jsonl",
            "demo_embeddings": "output/context_embeddings/skill_sentences.pkl",
            "query_embeddings": "output/context_embeddings/synthetic_jd_sentences_100.pkl",
            "uncertainty_audit": "output/self_annotator/extractor-1031/aggregated/uncertainty_audit.jsonl",
        }.items()}
        baseline = load_json(PROJECT_ROOT / "tests/fixtures/trf_retrieval_baseline.json")
        for rule in ("exact_votes", "span_f1", "span_jaccard"):
            paths = base if rule != "exact_votes" else {
                key: value for key, value in base.items() if key != "uncertainty_audit"
            }
            inputs = retrieval_core.load_inputs(paths, ranking_rule=rule)
            result = retrieval_core.retrieve(inputs["queries"][0], inputs)
            for key in ("nearest", "demonstrations"):
                actual = [{"idx": item["idx"], "similarity": item["similarity"],
                           "score": item["consistency"]["score"]} for item in result[key]]
                self.assertEqual(actual, baseline[rule][key])

    def test_auto_decisions_uses_latest_completed_full_idx_sentence_match(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.make_fixture(root)
            rows = read_jsonl(paths["decisions"])
            runs = root / "output/self_annotator"
            for name, completed, status, records in (
                ("old", "2026-01-01T00:00:00+00:00", "completed", rows),
                ("selected", "2026-02-01T00:00:00+00:00", "completed", rows),
                ("unfinished", "2026-03-01T00:00:00+00:00", "running", rows),
                ("wrong-sentence", "2026-04-01T00:00:00+00:00", "completed",
                 [{**rows[0], "sentence": "changed"}, *rows[1:]]),
                ("wrong-idx-type", "2026-05-01T00:00:00+00:00", "completed",
                 [{**rows[0], "idx": True}, *rows[1:]]),
            ):
                run_root = runs / name
                decision_path = run_root / "selected/decisions.jsonl"
                decision_path.parent.mkdir(parents=True, exist_ok=True)
                decision_path.write_text(
                    "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8"
                )
                write_json(run_root / "manifest.json", {
                    "status": status, "completed_at": completed,
                })
            selected = runs / "selected/selected/decisions.jsonl"
            self.assertEqual(auto_decisions_path(root, paths["demo_input"]), selected.resolve())
            args = helpful_runner.parse_args([
                "--run-id", "auto", "--example-set", str(paths["demo_input"]),
                "--test-set", str(paths["query_input"]), "--ranking-rule", "span_f1",
            ])
            embeddings_root = root / "output/context_embeddings"
            embeddings_root.mkdir(parents=True, exist_ok=True)
            for kind in ("demo", "query"):
                source = paths[f"{kind}_embeddings"]
                (embeddings_root / source.name).write_bytes(source.read_bytes())
            audit = runs / "selected/aggregated/uncertainty_audit.jsonl"
            audit.parent.mkdir(parents=True, exist_ok=True)
            audit.write_text("", encoding="utf-8")
            resolved = raw_paths(root, args, ranking_rule="span_f1")
            self.assertEqual(resolved["decisions"], selected.resolve())
            self.assertEqual(resolved["uncertainty_audit"], audit.resolve())
            args.decisions = str(runs / "old/selected/decisions.jsonl")
            old_audit = runs / "old/aggregated/uncertainty_audit.jsonl"
            old_audit.parent.mkdir(parents=True, exist_ok=True)
            old_audit.write_text("", encoding="utf-8")
            self.assertEqual(raw_paths(root, args, ranking_rule="span_f1")["decisions"],
                             (runs / "old/selected/decisions.jsonl").resolve())
            write_json(paths["demo_input"], [{"idx": 1, "sentence": "unmatched"}])
            with self.assertRaisesRegex(FileNotFoundError, "No completed self-annotation"):
                auto_decisions_path(root, paths["demo_input"])

    def test_snapshot_freezes_pseudo_labels_and_vectors_without_trf(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.make_fixture(root)
            inputs = retrieval_core.load_inputs(paths)
            result = retrieval_core.retrieve(inputs["queries"][0], inputs)
            self.assertEqual([item["idx"] for item in result["nearest"]], [1, 2])
            spans = result["demonstrations"][0]["pseudo_annotation"]["spans"]
            self.assertEqual([(item["start"], item["end"]) for item in spans], [(0, 3), (8, 11)])
            snapshot_root = root / "snapshot"
            snapshot.save_snapshot(snapshot_root, inputs, parameters={
                "neighbors": 50, "examples": 16, "ranking_rule": "exact_votes"
            }, sources=paths)
            loaded = snapshot.load_snapshot(snapshot_root, paths["query_input"])
            self.assertEqual(loaded["records"][0], result)
            self.assertEqual(loaded["demo_vectors"][1], (1.0, 0.0))
            self.assertEqual(
                helpful_core.annotate_example("SQL and SQL", spans),
                "<skill>SQL</skill> and <skill>SQL</skill>",
            )
            self.assertEqual(loaded["records"][0]["demonstrations"][1]["pseudo_annotation"],
                             {"has_skill": False, "spans": []})
            snapshot.save_snapshot(snapshot_root, inputs, parameters={
                "neighbors": 50, "examples": 16, "ranking_rule": "exact_votes"
            }, sources=paths)
            with self.assertRaisesRegex(ValueError, "conflicts"):
                snapshot.load_snapshot(snapshot_root, paths["query_input"], examples=1)
            write_json(paths["query_input"], [{"idx": 1, "sentence": "Changed"}])
            with self.assertRaisesRegex(ValueError, "idx/sentence"):
                snapshot.load_snapshot(snapshot_root, paths["query_input"])

    def test_decision_has_skill_flag_is_not_required_for_pseudo_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.make_fixture(root)
            rows = read_jsonl(paths["decisions"])
            rows[0]["has_skill"] = 0
            rows[1]["has_skill"] = 1
            paths["decisions"].write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            inputs = retrieval_core.load_inputs(paths)
            result = retrieval_core.retrieve(inputs["queries"][0], inputs)
            annotations = {
                item["idx"]: item["pseudo_annotation"]
                for item in result["demonstrations"]
            }
            self.assertTrue(annotations[1]["has_skill"])
            self.assertEqual(annotations[2], {"has_skill": False, "spans": []})
            prompts = helpful_core.build_prompts(inputs["queries"][0], result)
            self.assertIn('Pseudo-label: ["SQL", "SQL"]',
                          prompts["prompts"]["stage2"])
            snapshot_root = root / "snapshot"
            snapshot.save_snapshot(snapshot_root, inputs, parameters={
                "neighbors": 50, "examples": 16, "ranking_rule": "exact_votes"
            }, sources=paths)
            loaded = snapshot.load_snapshot(snapshot_root, paths["query_input"])
            self.assertEqual(loaded["records"][0], result)

    def test_trf_enrichment_does_not_mutate_shared_result_or_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.make_fixture(root)
            inputs = retrieval_core.load_inputs(paths)
            shared = retrieval_core.retrieve(inputs["queries"][0], inputs)
            before = json.dumps(shared, sort_keys=True)
            trf_inputs = {"demo_vectors": inputs["demo_vectors"],
                          "trf_words": ["sql"], "trf_vectors": {"sql": (1.0, 0.0)}}
            enriched = trf_core.attach_trfs(shared, trf_inputs, trf_top_k=1)
            self.assertEqual(json.dumps(shared, sort_keys=True), before)
            self.assertNotIn("pseudo_annotation", json.dumps(enriched))
            stage2 = trf_core.build_prompts(inputs["queries"][0], enriched)["stage2"]
            self.assertIn("TRFs", stage2)
            self.assertNotIn("Pseudo-label", stage2)
            self.assertNotIn("has_skill", stage2)

    def test_two_branch_prompt_records_use_identical_snapshot_examples(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.make_fixture(root)
            inputs = retrieval_core.load_inputs(paths)
            snapshot_root = root / "output/demo_retrieval/shared"
            snapshot.save_snapshot(snapshot_root, inputs, parameters={
                "neighbors": 50, "examples": 16, "ranking_rule": "exact_votes"
            }, sources=paths)
            trf_input = root / "trf.json"
            trf_vectors = root / "trf.pkl"
            write_json(trf_input, {"trfs": [{"rank": 1, "word": "sql"}]})
            trf_vectors.write_bytes(pickle.dumps({"sql": [1.0, 0.0]}))
            shared_args = ["--run-id", "preview", "--test-set", str(paths["query_input"]),
                           "--retrieval-input", str(snapshot_root)]
            helpful_args = helpful_runner.parse_args(shared_args)
            trf_args = trf_runner.parse_args([
                *shared_args, "--trf-input", str(trf_input),
                "--trf-embeddings", str(trf_vectors),
            ])
            helpful_view = resolve_retrieval(root, helpful_args)
            trf_view = resolve_retrieval(root, trf_args)
            public_before = json.dumps(trf_view["by_idx"][1], sort_keys=True)
            trf_view.update(trf_core.load_trf_inputs(
                {"trf_input": trf_input, "trf_embeddings": trf_vectors},
                trf_view["dimension"],
            ))
            h = helpful_runner._prompt_records(helpful_view, helpful_args)[0]
            t = trf_runner._prompt_records(trf_view, trf_args)[0]
            self.assertEqual([x["idx"] for x in h["retrieval"]["demonstrations"]],
                             [x["idx"] for x in t["retrieval"]["demonstrations"]])
            self.assertEqual(json.dumps(trf_view["by_idx"][1], sort_keys=True), public_before)
            self.assertIn("Pseudo-label", h["prompts"]["stage2"])
            self.assertNotIn("Pseudo-label", t["prompts"]["stage2"])
            snapshot_bytes = [(snapshot_root / name).read_bytes() for name in snapshot.FILES]
            client = FakeClient([
                '{"has_skill":true,"skills":["SQL"]}',
                '{"trfs":["sql"]}',
                '{"annotated_sentence":"Use <skill>SQL</skill>"}',
            ])
            with patch.object(trf_runner, "PROJECT_ROOT", root), patch.dict(
                "os.environ", {"DASHSCOPE_API_KEY": "fake",
                               "DASHSCOPE_BASE_URL": "https://example.invalid"}
            ):
                result = trf_runner.run(trf_runner.parse_args([*shared_args,
                    "--trf-input", str(trf_input), "--trf-embeddings", str(trf_vectors),
                    "--limit", "1"]), client_factory=lambda **_: client)
            self.assertEqual(result["statuses"], {"complete": 1})
            trf_process = read_jsonl(root / "output/trf_inference/preview/process.jsonl")[0]
            self.assertEqual([x["idx"] for x in trf_process["retrieval"]["demonstrations"]],
                             [x["idx"] for x in h["retrieval"]["demonstrations"]])
            self.assertEqual([(snapshot_root / name).read_bytes() for name in snapshot.FILES],
                             snapshot_bytes)

    def test_snapshot_rejects_corrupt_version_and_vector(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.make_fixture(root)
            inputs = retrieval_core.load_inputs(paths)
            snapshot_root = root / "snapshot"
            snapshot.save_snapshot(snapshot_root, inputs, parameters={
                "neighbors": 50, "examples": 16, "ranking_rule": "exact_votes"
            }, sources=paths)
            manifest_path = snapshot_root / "manifest.json"
            original = load_json(manifest_path)
            write_json(manifest_path, {**original, "schema_version": 99})
            with self.assertRaisesRegex(ValueError, "version"):
                snapshot.load_snapshot(snapshot_root, paths["query_input"])
            write_json(manifest_path, original)
            vector_path = snapshot_root / "selected_vectors.json"
            vectors = load_json(vector_path)
            vectors["1"] = [0.0, 0.0]
            write_json(vector_path, vectors)
            with self.assertRaisesRegex(ValueError, "not normalized"):
                snapshot.load_snapshot(snapshot_root, paths["query_input"])

    def test_same_dataset_exclusion_and_empty_pool(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.make_fixture(root)
            paths["query_input"] = paths["demo_input"]
            paths["query_embeddings"] = paths["demo_embeddings"]
            inputs = retrieval_core.load_inputs(paths)
            self.assertTrue(inputs["same_dataset"])
            first = retrieval_core.retrieve(inputs["queries"][0], inputs)
            self.assertNotIn(1, [item["idx"] for item in first["nearest"]])
            rows = read_jsonl(paths["decisions"])
            for item in rows:
                item["status"] = "unsolved"
            paths["decisions"].write_text("".join(json.dumps(row) + "\n" for row in rows))
            empty = retrieval_core.load_inputs(paths)
            self.assertEqual(retrieval_core.retrieve(empty["queries"][0], empty)
                             ["demonstrations"], [])
            with self.assertRaisesRegex(ValueError, "positive integers"):
                retrieval_core.retrieve(empty["queries"][0], empty, neighbors=0)

    def test_bad_spans_and_vectors_fail_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.make_fixture(root)
            rows = read_jsonl(paths["decisions"])
            rows[0]["accepted_span_details"][1]["start"] = 4
            paths["decisions"].write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "does not match sentence"):
                retrieval_core.load_inputs(paths)
            self.make_fixture(root)
            for value in ([0, 0], [float("inf"), 1], [1, 2, 3]):
                paths["query_embeddings"].write_bytes(pickle.dumps({1: value}))
                with self.assertRaisesRegex(ValueError, "zero|non-finite|dimension"):
                    retrieval_core.load_inputs(paths)


class HelpfulnessConversationTests(unittest.TestCase):
    def prompt_record(self) -> dict:
        evidence = {"demonstrations": [
            {"idx": 1, "sentence": "SQL and SQL", "pseudo_annotation": {
                "has_skill": True,
                "spans": [{"start": 0, "end": 3, "text": "SQL"},
                          {"start": 8, "end": 11, "text": "SQL"}],
            }},
            {"idx": 2, "sentence": "No explicit skill", "pseudo_annotation": {
                "has_skill": False, "spans": []
            }},
        ]}
        prepared = helpful_core.build_prompts({"idx": 1, "sentence": "Use SQL"}, evidence)
        return {"idx": 1, "sentence": "Use SQL", "retrieval": evidence, **prepared}

    def test_scores_are_complete_unique_and_integer(self) -> None:
        mapping = self.prompt_record()["example_id_map"]
        good = {"helpfulness": [
            {"example_id": 2, "score": 2, "reason": "Less similar"},
            {"example_id": 1, "score": 5, "reason": "Shows SQL"},
        ]}
        parsed = helpful_core.parse_stage2(json.dumps(good), mapping)
        self.assertEqual([item["example_id"] for item in parsed["helpfulness"]], [1, 2])
        variants = [
            [good["helpfulness"][0]],
            [good["helpfulness"][0], good["helpfulness"][0]],
            [{"example_id": 3, "score": 5, "reason": "Unknown"}],
            [{"example_id": 1, "score": True, "reason": "Bad"}, good["helpfulness"][0]],
            [{"example_id": 1, "score": 6, "reason": "Bad"}, good["helpfulness"][0]],
            [{"example_id": 1, "score": 1.5, "reason": "Bad"}, good["helpfulness"][0]],
        ]
        for rows in variants:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                helpful_core.parse_stage2(json.dumps({"helpfulness": rows}), mapping)
        self.assertEqual(helpful_core.parse_stage2('{"helpfulness":[]}', [])["helpfulness"], [])

    def test_single_field_parser_validates_repeated_spans_and_extra_fields(self) -> None:
        sentence = "SQL / SQL skills ."
        prediction, reconstruction = trf_core.parse_response_with_reconstruction(
            "stage3",
            '{"annotated_sentence":"<skill>SQL</skill> / <skill>SQL</skill> skills ."}',
            sentence,
        )
        self.assertEqual([(span["start"], span["end"]) for span in prediction["spans"]],
                         [(0, 3), (6, 9)])
        self.assertEqual(reconstruction["status"], "exact")
        self.assertEqual(trf_core.parse_response(
            "stage3", '{"annotated_sentence":"SQL / SQL skills ."}', sentence,
        ), {"has_skill": False, "spans": []})
        for content in (
            '{"has_skill":true,"annotated_sentence":"<skill>SQL</skill> / SQL skills ."}',
            '{"annotated_sentence":"<skill>SQL</skill> / SQL skills!"}',
            '{"annotated_sentence":"<skill>SQL / SQL skills ."}',
        ):
            with self.subTest(content=content), self.assertRaises((ValueError, TypeError)):
                trf_core.parse_response("stage3", content, sentence)


    def test_prompts_put_output_checks_after_examples_and_target_last(self) -> None:
        prompt = self.prompt_record()
        trf_stage1 = trf_core.build_prompts(
            {"idx": 1, "sentence": "Use SQL"}, {"demonstrations": []}
        )["stage1"]
        self.assertEqual(prompt["prompts"]["stage1"], trf_stage1)
        self.assertIn("string-list skills", prompt["prompts"]["stage1"])
        stage2 = prompt["prompts"]["stage2"]
        self.assertLess(stage2.index("Example 2:"), stage2.index("Output check:"))
        self.assertIn("Rate example IDs 1 through 2 exactly once", stage2)
        self.assertIn("at most 12 words", stage2)
        self.assertIn("Put all explanation text inside reason, never in a key", stage2)
        self.assertNotIn("source_id", stage2)
        self.assertNotIn("demo_idx", stage2)
        self.assertTrue(stage2.endswith("Check the keys and IDs silently before sending."))
        self.assertIn("never repeat a shared word", prompt["prompts"]["stage3"])
        self.assertIn("The Stage 1 Skill-term answer is only a preliminary reference",
                      prompt["prompts"]["stage3"])
        self.assertIn("Planning / Project Management skills",
                      prompt["prompts"]["stage3"])
        self.assertIn("exactly one field, annotated_sentence", prompt["prompts"]["stage3"])
        stage3 = prompt["prompts"]["stage3"]
        self.assertIn('target "supervision of Ph.D ."', stage3)
        self.assertIn('"<skill>supervision of Ph.D</skill> ."', stage3)
        self.assertLess(stage3.index("Example 2 (helpfulness="),
                        stage3.rindex('Target sentence: "Use SQL"'))
        self.assertIn("including spaces before punctuation", stage3)
        self.assertTrue(stage3.endswith("exactly one field, annotated_sentence."))
        self.assertNotIn('"has_skill":true,"annotated_sentence"',
                         prompt["prompts"]["stage3"])
        with self.assertRaisesRegex(ValueError, "invalid fields"):
            helpful_core.parse_stage2(json.dumps({"helpfulness": [
                {"example_id": 1, "score": 4, "reason": "Relevant", "source_id": 1},
                {"example_id": 2, "score": 3, "reason": "Somewhat relevant"},
            ]}), prompt["example_id_map"])

    def test_old_prompt_versions_are_unsupported_and_resume_float_tolerance(self) -> None:
        evidence = self.prompt_record()["retrieval"]
        for version in (
            "skill-helpfulness-three-stage-v2-scored-examples",
            "skill-helpfulness-three-stage-v3-literal-spans-strict-ratings",
            "skill-helpfulness-three-stage-v4-tagged-initial-and-final",
            "skill-helpfulness-three-stage-v5-stage1-final-check",
            "skill-helpfulness-three-stage-v6-trf-answer-formats",
        ):
            with self.subTest(version=version), self.assertRaisesRegex(
                ValueError, "Unsupported Helpfulness prompt version"
            ):
                helpful_core.build_prompts(
                    {"idx": 1, "sentence": "Use SQL"}, evidence,
                    prompt_version=version,
                )
        self.assertTrue(helpful_runner._same_prompt_snapshot(
            {"similarity": 0.5797420011412071}, {"similarity": 0.5797420011412063}
        ))
        self.assertFalse(helpful_runner._same_prompt_snapshot(
            {"similarity": 0.58}, {"similarity": 0.57}
        ))
        self.assertFalse(helpful_runner._same_prompt_snapshot(
            {"sentence": "original"}, {"sentence": "changed"}
        ))


    def test_empty_examples_continue_all_three_stages(self) -> None:
        evidence = {"demonstrations": []}
        prepared = helpful_core.build_prompts(
            {"idx": 9, "sentence": "No skill here"}, evidence
        )
        prompt = {"idx": 9, "sentence": "No skill here", "retrieval": evidence, **prepared}
        client = FakeClient([
            '{"has_skill":false,"skills":[]}',
            '{"helpfulness":[]}',
            '{"annotated_sentence":"No skill here"}',
        ])
        result = run_conversation(client, prompt, {"temperature": 0, "max_tokens": 100})
        self.assertEqual(result["prediction"], {"has_skill": False, "spans": []})
        self.assertEqual([len(history) for history in client.histories], [1, 3, 5])
        self.assertIn("No examples are available.", result["stage3_prompt"])
        self.assertIn('Return exactly {"helpfulness":[]}.', prompt["prompts"]["stage2"])

    def test_new_stage3_matches_trf_parser_for_repeated_words(self) -> None:
        sentence = "SQL and SQL"
        evidence = {"demonstrations": []}
        prepared = helpful_core.build_prompts({"idx": 9, "sentence": sentence}, evidence)
        prompt = {"idx": 9, "sentence": sentence, "retrieval": evidence, **prepared}
        answer = '{"annotated_sentence":"<skill>SQL</skill> and <skill>SQL</skill>"}'
        result = run_conversation(FakeClient([
            '{"has_skill":true,"skills":["SQL"]}', '{"helpfulness":[]}', answer,
        ]), prompt, {"temperature": 0, "max_tokens": 100})
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["prediction"],
                         trf_core.parse_response("stage3", answer, sentence))
        self.assertEqual([(span["start"], span["end"])
                          for span in result["prediction"]["spans"]],
                         [(0, 3), (8, 11)])

    def test_stage3_spacing_example_preserves_original_period(self) -> None:
        sentence = "supervision of Ph.D ."
        valid = '{"annotated_sentence":"<skill>supervision of Ph.D</skill> ."}'
        self.assertEqual(trf_core.parse_response("stage3", valid, sentence)["spans"],
                         [{"text": "supervision of Ph.D", "start": 0, "end": 19}])
        with self.assertRaisesRegex(ValueError, "insertion or deletion"):
            trf_core.parse_response(
                "stage3",
                '{"annotated_sentence":"<skill>supervision of Ph.D.</skill>"}',
                sentence,
            )

    def test_three_round_history_and_stage3_prediction(self) -> None:
        prompt = self.prompt_record()
        self.assertIn("boolean has_skill and string-list skills",
                      prompt["prompts"]["stage1"])
        stage2_prompt = prompt["prompts"]["stage2"]
        self.assertIn('Example 1:\nSentence: "SQL and SQL"\nPseudo-label: ["SQL", "SQL"]',
                      stage2_prompt)
        self.assertIn('Example 2:\nSentence: "No explicit skill"\nPseudo-label: []',
                      stage2_prompt)
        self.assertNotIn('Target sentence:', stage2_prompt)
        self.assertNotIn('Use SQL', stage2_prompt)
        self.assertNotIn('demo_idx=', stage2_prompt)
        self.assertNotIn('annotated_sentence', stage2_prompt)
        self.assertIn('helpfulness=<score from Stage 2>', prompt["prompts"]["stage3"])
        stage2_response = json.dumps({"helpfulness": [
            {"example_id": 2, "score": 2, "reason": 'Less "relevant"'},
            {"example_id": 1, "score": 5, "reason": "Shows SQL"},
        ]})
        responses = [
            '{"has_skill":false,"skills":[]}',
            stage2_response,
            '{"annotated_sentence":"Use <skill>SQL</skill>"}',
        ]
        client = FakeClient(responses)
        result = run_conversation(client, prompt, {"temperature": 0, "max_tokens": 100})
        self.assertEqual(result["status"], "complete")
        self.assertFalse(result["parsed"]["stage1"]["has_skill"])
        self.assertEqual(result["parsed"]["stage1"]["validation_status"], "valid")
        self.assertEqual(result["prediction"]["spans"], [{"text": "SQL", "start": 4, "end": 7}])
        self.assertEqual([len(history) for history in client.histories], [1, 3, 5])
        self.assertEqual(client.histories[2][1]["content"], responses[0])
        self.assertEqual(client.histories[2][3]["content"], responses[1])
        self.assertEqual(result["parsed"]["stage2"]["helpfulness"][0]["score"], 5)
        actual = client.histories[2][4]["content"]
        self.assertEqual(actual, result["stage3_prompt"])
        self.assertLess(actual.index('Example 1 (helpfulness=5)'),
                        actual.index('Example 2 (helpfulness=2)'))
        self.assertLess(actual.index('Example 2 (helpfulness=2)'),
                        actual.rindex('Target sentence: "Use SQL"'))
        self.assertIn('Pseudo-label: ["SQL", "SQL"]\nReason: "Shows SQL"', actual)
        self.assertIn('Pseudo-label: []\nReason: "Less \\"relevant\\""', actual)
        self.assertNotIn('demo_idx=', actual)
        self.assertNotIn('annotated_sentence":"SQL', actual)

    def test_invalid_stage1_is_audited_but_stage3_can_succeed(self) -> None:
        prompt = self.prompt_record()
        stage1 = '{"has_skill":true,"skills":[]}'
        client = FakeClient([
            stage1,
            '{"helpfulness":[{"example_id":1,"score":5,"reason":"SQL"},'
            '{"example_id":2,"score":2,"reason":"Other"}]}',
            '{"annotated_sentence":"Use SQL"}',
        ])
        result = run_conversation(client, prompt, {"temperature": 0, "max_tokens": 100})
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["parsed"]["stage1"]["validation_status"], "invalid")
        self.assertIn("inconsistent", result["parsed"]["stage1"]["error"]["message"])
        self.assertEqual(result["responses"]["stage1"]["content"], stage1)
        self.assertEqual(result["prediction"], {"has_skill": False, "spans": []})
        self.assertEqual([len(history) for history in client.histories], [1, 3, 5])
        self.assertEqual(client.histories[2][1]["content"], stage1)

        malformed = FakeClient([
            'not JSON',
            '{"helpfulness":[{"example_id":1,"score":5,"reason":"SQL"},'
            '{"example_id":2,"score":2,"reason":"Other"}]}',
            '{"annotated_sentence":"Use <skill>SQL</skill>"}',
        ])
        retried = run_conversation(malformed, prompt, {"temperature": 0, "max_tokens": 100})
        self.assertEqual(retried["status"], "complete")
        self.assertEqual(retried["parsed"]["stage1"]["validation_status"], "invalid")
        self.assertTrue(retried["prediction"]["has_skill"])

    def test_stage3_rejects_extra_field_and_keeps_null_prediction(self) -> None:
        client = FakeClient([
            '{"has_skill":false,"skills":[]}',
            '{"helpfulness":[{"example_id":1,"score":5,"reason":"SQL"},'
            '{"example_id":2,"score":2,"reason":"Other"}]}',
            '{"has_skill":false,"annotated_sentence":"Use <skill>SQL</skill>"}',
        ])
        result = run_conversation(client, self.prompt_record(),
                                  {"temperature": 0, "max_tokens": 100})
        self.assertEqual((result["status"], result["error"]["stage"]),
                         ("format_error", "stage3"))
        self.assertIn("unexpected fields", result["error"]["message"])
        self.assertIsNone(result["prediction"])
        self.assertIsNotNone(result["responses"]["stage3"])

    def test_format_and_request_failures_keep_raw_and_null_prediction(self) -> None:
        prompt = self.prompt_record()
        generation = {"temperature": 0, "max_tokens": 100}
        first_request_failure = FakeClient([], fail_at=1)
        first = run_conversation(first_request_failure, prompt, generation)
        self.assertEqual((first["status"], first["error"]["stage"]),
                         ("request_error", "stage1"))
        self.assertIsNone(first["responses"]["stage1"])
        self.assertEqual(len(first_request_failure.histories), 1)
        invalid = FakeClient(['{"has_skill":true,"annotated_sentence":"Use <skill>SQL</skill>"}',
                              '{"helpfulness":[]}', '{}'])
        result = run_conversation(invalid, prompt, generation)
        self.assertEqual((result["status"], result["error"]["stage"]),
                         ("format_error", "stage2"))
        self.assertEqual(result["responses"]["stage2"]["content"], '{"helpfulness":[]}')
        self.assertIsNone(result["prediction"])
        self.assertIsNone(result["stage3_prompt"])
        self.assertEqual(len(invalid.histories), 2)
        failing = FakeClient(['{"has_skill":true,"annotated_sentence":"Use <skill>SQL</skill>"}'], fail_at=2)
        result = run_conversation(failing, prompt, generation)
        self.assertEqual((result["status"], result["error"]["stage"]),
                         ("request_error", "stage2"))
        self.assertIsNotNone(result["responses"]["stage1"])
        self.assertIsNone(result["prediction"])
        self.assertIsNone(result["stage3_prompt"])
        stage3_failure = FakeClient([
            '{"has_skill":true,"annotated_sentence":"Use <skill>SQL</skill>"}',
            '{"helpfulness":[{"example_id":1,"score":5,"reason":"SQL"},'
            '{"example_id":2,"score":2,"reason":"Other"}]}',
        ], fail_at=3)
        result = run_conversation(stage3_failure, prompt, generation)
        self.assertEqual((result["status"], result["error"]["stage"]),
                         ("request_error", "stage3"))
        self.assertIn("Example 1 (helpfulness=5)", result["stage3_prompt"])

    def test_runner_resume_and_split_outputs_without_trf_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = SharedRetrievalTests().make_fixture(root)
            inputs = retrieval_core.load_inputs(paths)
            snapshot_root = root / "output/demo_retrieval/shared"
            snapshot.save_snapshot(snapshot_root, inputs, parameters={
                "neighbors": 50, "examples": 16, "ranking_rule": "exact_votes"
            }, sources=paths)
            argv = ["--run-id", "fake", "--test-set", str(paths["query_input"]),
                    "--retrieval-input", str(snapshot_root)]
            bad = FakeClient(['{"has_skill":true,"skills":["SQL"]}',
                              '{"helpfulness":[]}', '{}'])
            with patch.object(helpful_runner, "PROJECT_ROOT", root), patch.dict(
                "os.environ", {"DASHSCOPE_API_KEY": "fake",
                               "DASHSCOPE_BASE_URL": "https://example.invalid"}
            ):
                first = helpful_runner.run(helpful_runner.parse_args(argv),
                                           client_factory=lambda **_: bad)
                self.assertEqual(first["statuses"], {"format_error": 1})
                run_root = root / "output/helpfulness_inference/fake"
                self.assertIsNone(read_jsonl(run_root / "prompts.jsonl")[0]
                                  ["prompts"]["stage3"])
                good = FakeClient([
                    '{"has_skill":true,"skills":["SQL"]}',
                    '{"helpfulness":[{"example_id":1,"score":5,"reason":"SQL"},'
                    '{"example_id":2,"score":2,"reason":"Other"}]}',
                    '{"annotated_sentence":"Use <skill>SQL</skill>"}',
                ])
                second = helpful_runner.run(helpful_runner.parse_args([*argv, "--resume"]),
                                            client_factory=lambda **_: good)
            self.assertEqual(second["statuses"], {"complete": 1})
            self.assertEqual(good.call_parameters, [(0.0, 4096)] * 3)
            self.assertEqual(len(read_jsonl(run_root / "attempts.jsonl")), 2)
            template = load_json(run_root / "prompts/records.json")[0]
            self.assertIn("helpfulness=<score from Stage 2>",
                          template["prompts"]["stage3"])
            actual_prompt = read_jsonl(run_root / "prompts.jsonl")[0]["prompts"]["stage3"]
            self.assertIn("Example 1 (helpfulness=5)", actual_prompt)
            self.assertNotIn("<score from Stage 2>", actual_prompt)
            self.assertEqual(actual_prompt, good.histories[2][4]["content"])
            process = read_jsonl(run_root / "process.jsonl")[0]
            self.assertEqual(process["example_id_map"], [
                {"example_id": 1, "demo_idx": 1}, {"example_id": 2, "demo_idx": 2}
            ])
            self.assertEqual(process["parsed"]["stage2"]["helpfulness"][0]["score"], 5)
            self.assertEqual(process["retrieval_source"]["mode"], "snapshot")
            self.assertEqual(read_jsonl(run_root / "predictions.jsonl")[0]["prediction"],
                             {"has_skill": True,
                              "spans": [{"text": "SQL", "start": 4, "end": 7}]})
            self.assertEqual(load_json(run_root / "summary.json")["usage_all_attempts"]
                             ["total_tokens"], 25)

    def test_runner_persists_soft_stage1_error_and_final_stage3_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = SharedRetrievalTests().make_fixture(root)
            inputs = retrieval_core.load_inputs(paths)
            snapshot_root = root / "output/demo_retrieval/shared"
            snapshot.save_snapshot(snapshot_root, inputs, parameters={
                "neighbors": 50, "examples": 16, "ranking_rule": "exact_votes"
            }, sources=paths)
            argv = ["--run-id", "soft-stage1", "--test-set", str(paths["query_input"]),
                    "--retrieval-input", str(snapshot_root)]
            client = FakeClient([
                '{"has_skill":true,"skills":[]}',
                '{"helpfulness":[{"example_id":1,"score":5,"reason":"SQL"},'
                '{"example_id":2,"score":2,"reason":"Other"}]}',
                '{"annotated_sentence":"Use <skill>SQL</skill>"}',
            ])
            with patch.object(helpful_runner, "PROJECT_ROOT", root), patch.dict(
                "os.environ", {"DASHSCOPE_API_KEY": "fake",
                               "DASHSCOPE_BASE_URL": "https://example.invalid"}
            ):
                result = helpful_runner.run(helpful_runner.parse_args(argv),
                                            client_factory=lambda **_: client)
            self.assertEqual(result["statuses"], {"complete": 1})
            run_root = root / "output/helpfulness_inference/soft-stage1"
            process = read_jsonl(run_root / "process.jsonl")[0]
            self.assertEqual(process["parsed"]["stage1"]["validation_status"], "invalid")
            self.assertIn('"skills":[]', process["responses"]["stage1"]["content"])
            prediction = read_jsonl(run_root / "predictions.jsonl")[0]
            self.assertEqual(prediction, {
                "idx": 1, "sentence": "Use SQL",
                "prediction": {"has_skill": True,
                               "spans": [{"text": "SQL", "start": 4, "end": 7}]},
            })

    def test_old_prompt_versions_cannot_resume(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = SharedRetrievalTests().make_fixture(root)
            inputs = retrieval_core.load_inputs(paths)
            snapshot_root = root / "output/demo_retrieval/shared"
            snapshot.save_snapshot(snapshot_root, inputs, parameters={
                "neighbors": 50, "examples": 16, "ranking_rule": "exact_votes"
            }, sources=paths)
            argv = ["--run-id", "legacy", "--test-set", str(paths["query_input"]),
                    "--retrieval-input", str(snapshot_root)]
            client = FakeClient([
                '{"has_skill":true,"skills":["SQL"]}',
                '{"helpfulness":[{"example_id":1,"score":5,"reason":"SQL"},'
                '{"example_id":2,"score":2,"reason":"Other"}]}',
                '{"annotated_sentence":"Use <skill>SQL</skill>"}',
            ])
            with patch.object(helpful_runner, "PROJECT_ROOT", root), patch.dict(
                "os.environ", {"DASHSCOPE_API_KEY": "fake",
                               "DASHSCOPE_BASE_URL": "https://example.invalid"}
            ):
                result = helpful_runner.run(helpful_runner.parse_args(argv),
                                            client_factory=lambda **_: client)
                self.assertEqual(result["statuses"], {"complete": 1})
                manifest_path = root / "output/helpfulness_inference/legacy/manifest.json"
                for version in (
                    "skill-helpfulness-three-stage-v2-scored-examples",
                    "skill-helpfulness-three-stage-v3-literal-spans-strict-ratings",
                    "skill-helpfulness-three-stage-v4-tagged-initial-and-final",
                    "skill-helpfulness-three-stage-v5-stage1-final-check",
                    "skill-helpfulness-three-stage-v6-trf-answer-formats",
                ):
                    manifest = load_json(manifest_path)
                    manifest["compatibility"]["prompt_version"] = version
                    write_json(manifest_path, manifest)
                    with self.subTest(version=version), self.assertRaisesRegex(
                        ValueError, "Cannot resume Helpfulness run with prompt version"
                    ):
                        helpful_runner.run(helpful_runner.parse_args([*argv, "--resume"]))
                    self.assertEqual(load_json(manifest_path)["compatibility"]
                                     ["prompt_version"], version)


    def test_runner_max_tokens_override_is_explicit_and_resume_checked(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = SharedRetrievalTests().make_fixture(root)
            inputs = retrieval_core.load_inputs(paths)
            snapshot_root = root / "output/demo_retrieval/shared"
            snapshot.save_snapshot(snapshot_root, inputs, parameters={
                "neighbors": 50, "examples": 16, "ranking_rule": "exact_votes"
            }, sources=paths)
            base = ["--run-id", "tokens", "--test-set", str(paths["query_input"]),
                    "--retrieval-input", str(snapshot_root)]
            client = FakeClient([
                '{"has_skill":true,"skills":["SQL"]}',
                '{"helpfulness":[{"example_id":1,"score":5,"reason":"SQL"},'
                '{"example_id":2,"score":2,"reason":"Other"}]}',
                '{"annotated_sentence":"Use <skill>SQL</skill>"}',
            ])
            with patch.object(helpful_runner, "PROJECT_ROOT", root), patch.dict(
                "os.environ", {"DASHSCOPE_API_KEY": "fake",
                               "DASHSCOPE_BASE_URL": "https://example.invalid"}
            ):
                result = helpful_runner.run(
                    helpful_runner.parse_args([*base, "--max-tokens", "2048"]),
                    client_factory=lambda **_: client,
                )
                self.assertEqual(result["statuses"], {"complete": 1})
                self.assertEqual(client.call_parameters, [(0.0, 2048)] * 3)
                with self.assertRaisesRegex(ValueError, "settings differ"):
                    helpful_runner.run(helpful_runner.parse_args([*base, "--resume"]))


if __name__ == "__main__":
    unittest.main()
