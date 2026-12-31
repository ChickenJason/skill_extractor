"""Offline retrieval parity, shared snapshots, and fake-client helpfulness tests."""

from __future__ import annotations

import json
import pickle
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from tests.run_fixtures import publish_decisions, publish_targets, trf_metadata
from trf_interaction.core import annotate
from trf_interaction.sources import validate_parameters
from common import skill_spans
from common.io_utils import load_json, read_jsonl  # noqa: E402
from demo_retrieval import core as retrieval_core, snapshot  # noqa: E402
from demo_retrieval import runner as retrieval_runner  # noqa: E402
from demo_retrieval.cli import raw_paths  # noqa: E402
from demo_retrieval.runtime import resolve_retrieval  # noqa: E402
from helpfulness_inference import core as helpful_core, runner as helpful_runner  # noqa: E402
from helpfulness_inference.AskQwen_helpfulness import run_conversation  # noqa: E402
from self_annotator.config import load_config
from trf_inference import core as trf_core, runner as trf_runner  # noqa: E402


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def publish_dated_decisions(path: Path, completed_at: str) -> None:
    publish_decisions(path)
    manifest = path.parent.parent / "manifest.json"
    write_json(manifest, {**load_json(manifest), "completed_at": completed_at})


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
            raise TimeoutError("fake request failed")
        return {
            "content": self.responses[number - 1], "response_id": f"fake-{number}",
            "finish_reason": "stop", "attempts": 1, "latency_ms": 1,
            "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
        }


def refresh_snapshot_digest(root, name):
    """Exercise semantic checks independently of content digest validation."""
    from common.io_utils import sha256_file, sha256_json
    manifest = load_json(root / "manifest.json")
    manifest["contents"][name] = sha256_file(root / name)
    manifest["identity"] = sha256_json({k: v for k, v in manifest.items()
                                        if k not in ("identity", "created_at")})
    write_json(root / "manifest.json", manifest)


class SharedRetrievalTests(unittest.TestCase):
    def make_fixture(self, root: Path) -> dict[str, Path]:
        demo = root / "demos.json"
        query = root / "queries.json"
        decisions = root / "annotation/selected/decisions.jsonl"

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
        from common.io_utils import sha256_file
        rows = read_jsonl(decisions)
        for row in rows:
            row["source_sha256"] = sha256_file(demo)
        decisions.write_text("".join(json.dumps(row) + "\n" for row in rows))
        publish_decisions(decisions)
        demo_vectors.write_bytes(pickle.dumps({1: [2.0, 0.0], 2: [0.0, 2.0], 3: [1.0, 1.0]}))
        query_vectors.write_bytes(pickle.dumps({1: [3.0, 0.0]}))
        cfg = load_config(PROJECT_ROOT / "config/self_annotator_qwen.json")
        cfg["model"]["name"] = "qwen-fake"
        cfg["generation"].update(max_tokens=128, timeout_seconds=1, max_retries=1)
        cfg["provider"]["name"] = "qwen"
        cfg.pop("aggregation")
        write_json(root / "config/self_annotator_qwen.json", cfg)
        return {"demo_input": demo, "query_input": query, "decisions": decisions,
                "demo_embeddings": demo_vectors, "query_embeddings": query_vectors}

    def test_three_ranking_rules_with_local_samples(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.make_fixture(root)
            audit = root / "uncertainty_audit.jsonl"
            rows = read_jsonl(paths["decisions"])
            for row in rows[:2]:
                labels = [span["label_id"] for span in row["accepted_span_details"]]
                row["valid_sample_indexes"] = list(range(5))
                row["sample_label_ids"] = {str(i): labels for i in range(5)}
            audit.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            publish_decisions(paths["decisions"], audit)
            for rule in ("exact_votes", "span_f1", "span_jaccard"):
                if rule != "exact_votes":
                    paths["uncertainty_audit"] = audit
                inputs = retrieval_core.load_inputs(paths, ranking_rule=rule)
                result = retrieval_core.retrieve(inputs["queries"][0], inputs)
                for key in ("nearest", "demonstrations"):
                    self.assertEqual([item["idx"] for item in result[key]], [1, 2])
                    self.assertEqual([item["similarity"] for item in result[key]], [1., 0.])
                    self.assertEqual([item["consistency"]["score"] for item in result[key]],
                                     [5., 5.] if rule == "exact_votes" else [1., 1.])

    def test_direct_retrieval_rejects_incomplete_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.make_fixture(root)
            path = paths["decisions"]
            manifest = path.parent.parent / "manifest.json"
            original = retrieval_core.load_inputs(paths)
            rows = read_jsonl(path)
            for row in rows:
                for field in ("dataset_id", "record_id", "source_sha256"):
                    row.pop(field)
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            for header in (
                {"status": "completed"},
                {"status": "completed_with_errors", "schema_version": 1,
                 "settings": {"selected_count": 99}, "decisions_sha256": "stale"},
            ):
                write_json(manifest, header)
                with self.assertRaises(ValueError):
                    retrieval_core.load_inputs(paths)
            for status in ("running", "failed", "preview", None):
                write_json(manifest, {"status": status})
                with self.assertRaises(ValueError):
                    retrieval_core.load_inputs(paths)

    def test_span_rules_require_exact_votes_and_counts_in_both_branches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.make_fixture(root)
            rows = read_jsonl(paths["decisions"])
            for row in rows[:2]:
                positive = row["status"] == "accepted"
                row["existence_consensus"] = {"valid_votes": 3, "invalid_votes": 2,
                                              "has_skill_votes": 3 if positive else 0,
                                              "no_skill_votes": 0 if positive else 3}
                for detail in row["accepted_span_details"]:
                    detail["exact_votes"] = 3 if detail["label_id"] == "a" else 2
                    detail.pop("sample_indexes")
            paths["decisions"].write_text("".join(json.dumps(row) + "\n" for row in rows))
            audit = root / "reordered.jsonl"
            samples = [
                {"idx": 3},
                {"idx": 2, "valid_sample_indexes": [0, 1, 4],
                 "sample_label_ids": {"0": [], "1": [], "4": []}},
                {"idx": 1, "valid_sample_indexes": [0, 1, 4],
                 "sample_label_ids": {"0": ["a", "b"], "1": ["a"], "4": ["a", "b"]}},
            ]
            audit.write_text("".join(json.dumps(r) + "\n" for r in samples))
            trfs = root / "trf.json"
            write_json(trfs, {"mode": "trf",
                              "trfs": [{"rank": 1, "word": "sql"}]})
            vectors = root / "trf.pkl"
            vectors.write_bytes(pickle.dumps({"sql": [1., 0.]}))
            publish_decisions(paths["decisions"], audit)
            trf_metadata(trfs, vectors, paths["decisions"])
            for rule, expected in (("span_f1", (2 + 2 / 3) / 3), ("span_jaccard", 2.5 / 3)):
                args = ["--run-id", "check", "--example-set", str(paths["demo_input"]),
                        "--test-set", str(paths["query_input"]), "--decisions", str(paths["decisions"]),
                        "--demo-embeddings", str(paths["demo_embeddings"]),
                        "--query-embeddings", str(paths["query_embeddings"]),
                        "--ranking-rule", rule, "--uncertainty-audit", str(audit)]
                helpful = resolve_retrieval(root, helpful_runner.parse_args(args))
                trf = trf_runner.load_inputs(root, trf_runner.parse_args([
                    *args, "--trf-input", str(trfs), "--trf-embeddings", str(vectors),
                ]))
                self.assertEqual(trf["by_idx"], helpful["by_idx"])
                demos = helpful["by_idx"][1]["demonstrations"]
                self.assertEqual([item["idx"] for item in demos], [2, 1])
                self.assertAlmostEqual(demos[1]["consistency"]["score"], expected)
                self.assertEqual(demos[0]["consistency"]["score"], 1.)
                self.assertEqual(trf["ranking_metadata"], helpful["ranking_metadata"])
                self.assertEqual(helpful["ranking_metadata"], {
                    "tie_break": "score_desc, valid_votes_desc, similarity_desc, idx_asc",
                })
                params = {**helpful["parameters"], **helpful["ranking_metadata"]}
                self.assertEqual(validate_parameters(params), params)
                with self.assertRaisesRegex(ValueError, "unsupported retrieval"):
                    validate_parameters({**params, "tie_break": "score_desc, similarity_desc, idx_asc"})
            rows[0]["accepted_span_details"][0].pop("exact_votes")
            paths["decisions"].write_text("".join(json.dumps(row) + "\n" for row in rows))
            publish_decisions(paths["decisions"], audit)
            paths["uncertainty_audit"] = audit
            for rule in ("exact_votes", "span_f1", "span_jaccard"):
                with self.assertRaisesRegex(ValueError, "idx=1 has invalid exact_votes"):
                    retrieval_core.load_inputs(paths, ranking_rule=rule)

    def test_low_support_is_excluded_before_neighbors_and_snapshot_preserves_ties(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.make_fixture(root)
            paths["uncertainty_audit"] = root / "audit.jsonl"
            rows = read_jsonl(paths["decisions"])
            for valid in (0, 1, 2, 3):
                rows[0]["existence_consensus"] = {"valid_votes": valid, "invalid_votes": 5 - valid,
                                                    "has_skill_votes": valid, "no_skill_votes": 0}
                for span in rows[0]["accepted_span_details"]:
                    span.update(exact_votes=valid, sample_indexes=list(range(valid)))
                paths["decisions"].write_text("".join(json.dumps(row) + "\n" for row in rows))
                audit = [
                    {"idx": 1, "valid_sample_indexes": list(range(valid)),
                     "sample_label_ids": {str(i): ["a", "b"] for i in range(valid)}},
                    {"idx": 2, "valid_sample_indexes": list(range(5)),
                     "sample_label_ids": {str(i): [] for i in range(5)}},
                    {"idx": 3},
                ]
                paths["uncertainty_audit"].write_text("".join(json.dumps(row) + "\n" for row in audit))
                publish_decisions(paths["decisions"], paths["uncertainty_audit"])
                for rule in ("span_f1", "span_jaccard"):
                    inputs = retrieval_core.load_inputs(paths, ranking_rule=rule)
                    result = retrieval_core.retrieve(inputs["queries"][0], inputs, neighbors=2)
                    expected = [1, 2] if valid == 3 else [2]
                    self.assertEqual([row["idx"] for row in result["nearest"]], expected)
                    self.assertEqual([row["idx"] for row in result["demonstrations"]], expected[::-1])
                    if valid == 3:
                        manifest = snapshot.save_snapshot(root / rule, inputs, sources=paths, parameters={
                            "neighbors": 2, "examples": 16, "ranking_rule": rule,
                        })
                        self.assertNotIn("ranking_version", manifest)
                        self.assertIn("valid_votes_desc", manifest["parameters"]["tie_break"])
                        loaded = snapshot.load_snapshot(root / rule, paths["query_input"])
                        self.assertEqual(loaded["records"], [result])

    def test_direct_retrieval_requires_decisions(self) -> None:
        inputs = ["--example-set", "demos.json", "--test-set", "queries.json"]
        for parser, flags in (
            (helpful_runner.parse_args, ["--run-id", "direct"]),
            (trf_runner.parse_args, ["--run-id", "direct", "--trf-input", "terms.json",
                                     "--trf-embeddings", "terms.pkl"]),
            (retrieval_runner.parse_args, ["--retrieval-id", "direct"]),
        ):
            with self.subTest(entry=parser.__module__), patch("sys.stderr", new_callable=StringIO) as err:
                with self.assertRaises(SystemExit) as error:
                    parser([*flags, *inputs])
                self.assertEqual(error.exception.code, 2)
                self.assertIn("--decisions", err.getvalue().splitlines()[-1])

    def test_explicit_decisions_determine_audit_even_with_another_matching_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.make_fixture(root)
            other = root / "output/self_annotator/other/selected/decisions.jsonl"
            other.parent.mkdir(parents=True)
            other.write_bytes(paths["decisions"].read_bytes())
            publish_dated_decisions(other, completed_at="2099-01-01T00:00:00Z")
            embeddings_root = root / "output/context_embeddings"
            embeddings_root.mkdir(parents=True)
            for kind in ("demo", "query"):
                source = paths[f"{kind}_embeddings"]
                (embeddings_root / source.name).write_bytes(source.read_bytes())
            audit = paths["decisions"].parent.parent / "aggregated/uncertainty_audit.jsonl"
            audit.parent.mkdir()
            audit.write_text("", encoding="utf-8")
            args = helpful_runner.parse_args([
                "--run-id", "direct", "--example-set", str(paths["demo_input"]),
                "--test-set", str(paths["query_input"]), "--ranking-rule", "span_f1",
                "--decisions", str(paths["decisions"].relative_to(root)),
            ])
            resolved = raw_paths(root, args, ranking_rule="span_f1")
            self.assertEqual(resolved["decisions"], paths["decisions"].resolve())
            self.assertEqual(resolved["uncertainty_audit"], audit.resolve())
            for missing in (None, "", "  "):
                args.decisions = missing
                with self.assertRaisesRegex(ValueError, "--decisions"):
                    raw_paths(root, args, ranking_rule="exact_votes")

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
                annotate("SQL and SQL", {"spans": spans}),
                "<skill>SQL</skill> and <skill>SQL</skill>",
            )
            self.assertEqual(loaded["records"][0]["demonstrations"][1]["pseudo_annotation"],
                             {"has_skill": False, "spans": []})
            with self.assertRaises(FileExistsError):
                snapshot.save_snapshot(snapshot_root, inputs, parameters={
                    "neighbors": 50, "examples": 16, "ranking_rule": "exact_votes"
                }, sources=paths)
            with self.assertRaisesRegex(ValueError, "conflicts"):
                snapshot.load_snapshot(snapshot_root, paths["query_input"], examples=1)
            write_json(paths["query_input"], [{"idx": 1, "sentence": "Changed"}])
            with self.assertRaisesRegex(ValueError, "query differs"):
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
            publish_decisions(paths["decisions"])
            inputs = retrieval_core.load_inputs(paths)
            result = retrieval_core.retrieve(inputs["queries"][0], inputs)
            annotations = {
                item["idx"]: item["pseudo_annotation"]
                for item in result["demonstrations"]
            }
            self.assertTrue(annotations[1]["has_skill"])
            self.assertEqual(annotations[2], {"has_skill": False, "spans": []})
            prompts = helpful_core.build_prompts({**inputs["queries"][0], "query_decision": {"status": "negative", "spans": []}}, result)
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
            stage2 = trf_core.build_prompts({**inputs["queries"][0], "query_decision": {"status": "negative", "spans": []}}, enriched)["stage2"]
            self.assertIn("TRFs", stage2)
            self.assertNotIn("Pseudo-label", stage2)
            self.assertNotIn("has_skill", stage2)

    def test_two_branch_prompt_records_use_identical_snapshot_examples(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.make_fixture(root)
            inputs = retrieval_core.load_inputs(paths)
            snapshot_root = root / "output/demo_retrieval/shared"
            manifest = snapshot.save_snapshot(snapshot_root, inputs, parameters={
                "neighbors": 50, "examples": 16, "ranking_rule": "exact_votes"
            }, sources=paths)
            original = load_json(snapshot_root / "manifest.json")
            self.assertNotIn("schema_version", original)
            self.assertNotIn("ranking_version", original)
            self.assertNotIn("ranking_version", original["parameters"])
            for target, message in ((manifest, "manifest fields"), (manifest["parameters"], "ranking parameters")):
                target["ranking_version"] = "skill-trf-ranking-v2"
                write_json(snapshot_root / "manifest.json", manifest)
                refresh_snapshot_digest(snapshot_root, "records.json")
                with self.assertRaisesRegex(ValueError, message):
                    snapshot.load_snapshot(snapshot_root, paths["query_input"])
                target.pop("ranking_version")
            manifest["parameters"]["tie_break"] = "other"
            write_json(snapshot_root / "manifest.json", manifest)
            refresh_snapshot_digest(snapshot_root, "records.json")
            with self.assertRaisesRegex(ValueError, "ranking order"):
                snapshot.load_snapshot(snapshot_root, paths["query_input"])
            write_json(snapshot_root / "manifest.json", original)
            trf_input = root / "trf.json"
            trf_vectors = root / "trf.pkl"
            write_json(trf_input, {"mode": "trf", "trfs": [{"rank": 1, "word": "sql"}]})
            trf_vectors.write_bytes(pickle.dumps({"sql": [1.0, 0.0]}))
            trf_metadata(trf_input, trf_vectors, paths["decisions"])
            shared_args = ["--run-id", "preview", "--test-set", str(paths["query_input"]),
                           "--query-decisions", str(publish_targets(paths["query_input"])),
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
            self.assertNotIn("ranking_version", h)
            self.assertIn("example_id_map", h)
            self.assertEqual(h["retrieval_source"], helpful_view["source"])
            for prompt in (h, t):
                self.assertEqual([x["idx"] for x in prompt["retrieval"]["demonstrations"]], [1, 2])
            self.assertEqual(json.dumps(trf_view["by_idx"][1], sort_keys=True), public_before)
            self.assertIn("Pseudo-label", h["prompts"]["stage2"])
            self.assertNotIn("Pseudo-label", t["prompts"]["stage2"])
            snapshot_bytes = [(snapshot_root / name).read_bytes() for name in snapshot.FILES]
            client = FakeClient([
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
            saved = load_json(root / "output/trf_inference/preview/manifest.json")["settings"]["retrieval"]
            self.assertNotIn("ranking_version", saved)
            self.assertEqual(saved["tie_break"], original["parameters"]["tie_break"])
            trf_process = read_jsonl(root / "output/trf_inference/preview/process.jsonl")[0]
            self.assertEqual([x["idx"] for x in trf_process["retrieval"]["demonstrations"]],
                             [x["idx"] for x in h["retrieval"]["demonstrations"]])
            self.assertEqual([(snapshot_root / name).read_bytes() for name in snapshot.FILES],
                             snapshot_bytes)

    def test_snapshot_rejects_replaced_metadata_and_records(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.make_fixture(root)
            target = root / "snapshot"
            manifest = snapshot.save_snapshot(target, retrieval_core.load_inputs(paths), parameters={
                "neighbors": 2, "examples": 1, "ranking_rule": "exact_votes"
            }, sources=paths)
            for key in ("sources", "eligible_examples", "same_dataset"):
                manifest.pop(key)
            manifest["query_count"] = 99
            manifest["parameters"].pop("tie_break")
            write_json(target / "manifest.json", manifest)
            records = load_json(target / "records.json")
            record = records[0]
            record["nearest"].reverse()
            record["nearest"][0].pop("pseudo_annotation")
            record["nearest"].append(record["nearest"][0])
            record["demonstrations"][0].update(similarity=2, consistency={"score": None})
            write_json(target / "records.json", records)

            args = helpful_runner.parse_args(["--run-id", "preview", "--test-set",
                                             str(paths["query_input"]), "--retrieval-input", str(target)])
            with self.assertRaisesRegex(ValueError, "manifest fields"):
                resolve_retrieval(root, args)

    def test_snapshot_validates_selected_examples_independently_of_neighbors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = self.make_fixture(root)
            target = root / "snapshot"
            snapshot.save_snapshot(target, retrieval_core.load_inputs(paths), parameters={
                "neighbors": 2, "examples": 2, "ranking_rule": "exact_votes"
            }, sources=paths)
            record = load_json(target / "records.json")[0]
            positive, negative = record["demonstrations"]
            bad_span = {"has_skill": True, "spans": [{"start": 1, "end": 4, "text": "SQL"}]}
            for selected, error in (
                ([positive, positive], "Duplicate"),
                ([{**positive, "sentence": record["sentence"]}, negative], "own example"),
                ([{**positive, "idx": True}, negative], "invalid idx"),
                ([{**positive, "pseudo_annotation": bad_span}, negative], "does not match sentence"),
                ([positive, {**negative, "pseudo_annotation": {"has_skill": True, "spans": []}}],
                 "inconsistent pseudo annotation"),
                ([positive], "vectors do not align"),
            ):
                with self.subTest(error=error):
                    write_json(target / "records.json", [{**record, "demonstrations": selected}])
                    refresh_snapshot_digest(target, "records.json")
                    with self.assertRaisesRegex(ValueError, error):
                        snapshot.load_snapshot(target, paths["query_input"])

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
            for field, value in (("schema_version", 99), ("future", True), ("mode", "inference")):
                write_json(manifest_path, {**original, field: value})
                refresh_snapshot_digest(snapshot_root, "records.json")
                with self.assertRaisesRegex(ValueError, "mode" if field == "mode" else "manifest fields"):
                    snapshot.load_snapshot(snapshot_root, paths["query_input"])
            write_json(manifest_path, original)
            vector_path = snapshot_root / "selected_vectors.json"
            vectors = load_json(vector_path)
            for vector, error in (([0.0, 0.0], "not normalized"), ([1.0], "invalid"),
                                  ([float("inf"), 0.0], "invalid")):
                write_json(vector_path, {**vectors, "1": vector})
                refresh_snapshot_digest(snapshot_root, "selected_vectors.json")
                with self.assertRaisesRegex(ValueError, error):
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
                item.update(status="unsolved", has_skill=None, accepted_span_details=[])
            paths["decisions"].write_text("".join(json.dumps(row) + "\n" for row in rows))
            publish_decisions(paths["decisions"])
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
            publish_decisions(paths["decisions"])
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
        prepared = helpful_core.build_prompts({"idx": 1, "sentence": "Use SQL", "query_decision": {"status": "negative", "spans": []}}, evidence)
        return {"idx": 1, "sentence": "Use SQL", "retrieval": evidence, **prepared,
                "query_decision": {"status": "negative", "spans": []}}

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

    def test_reason_limit_counts_whitespace_without_rewriting_text(self) -> None:
        mapping = [{"example_id": 1}]
        def parse(reason):
            data = {"helpfulness": [{"example_id": 1, "score": 5, "reason": reason}]}
            return helpful_core.parse_stage2(json.dumps(data), mapping)["helpfulness"][0]

        for count in (1, 15, 16):
            reason = " \t" + " \n  ".join(["problem-solving"] * count) + ". "
            self.assertEqual(parse(reason)["reason"], reason)
        for bad in (None, True, 4, [], "", "  \n\t"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "non-empty"):
                parse(bad)
        with self.assertRaisesRegex(ValueError, r"example_id=1 reason exceeds 16 words \(got 17\)"):
            parse("word " * 17)

    def test_long_reason_stops_stage2_and_preserves_response(self) -> None:
        prompt = self.prompt_record()
        ratings = json.dumps({"helpfulness": [
            {"example_id": 1, "score": 5, "reason": "word " * 16},
            {"example_id": 2, "score": 3, "reason": "word " * 17},
        ]})
        replies = [ratings, '{"annotated_sentence":"Use SQL"}']
        client = FakeClient(replies)
        generation = {"temperature": 0, "max_tokens": 4096}
        result = run_conversation(client, prompt, generation)
        self.assertEqual([len(h) for h in client.histories], [1])
        self.assertEqual((result["status"], result["error"]["stage"]), ("format_error", "stage2"))
        self.assertIn("example_id=2 reason exceeds 16 words (got 17)", result["error"]["message"])
        self.assertEqual(result["responses"]["stage2"]["content"], ratings)
        self.assertIsNone(result["stage3_prompt"])
        self.assertIsNone(result["prediction"])

        prompt.pop("max_reason_words")
        prompt["prompts"]["stage2"] = prompt["prompts"]["stage2"].replace("16 words", "12 words")
        with self.assertRaisesRegex(ValueError, "max_reason_words"):
            run_conversation(FakeClient(replies), prompt, generation)

    def test_single_field_parser_validates_repeated_spans_and_extra_fields(self) -> None:
        sentence = "SQL / SQL skills ."
        prediction, reconstruction = skill_spans.parse_response_with_reconstruction(
            '{"annotated_sentence":"<skill>SQL</skill> / <skill>SQL</skill> skills ."}',
            sentence,
        )
        self.assertEqual([(span["start"], span["end"]) for span in prediction["spans"]],
                         [(0, 3), (6, 9)])
        self.assertEqual(reconstruction["status"], "exact")
        self.assertEqual(skill_spans.parse_stage3_with_annotation('{"annotated_sentence":"SQL / SQL skills ."}', sentence,
        )[0], {"has_skill": False, "spans": []})
        for content in (
            '{"has_skill":true,"annotated_sentence":"<skill>SQL</skill> / SQL skills ."}',
            '{"annotated_sentence":"<skill>SQL</skill> / SQL skills!"}',
            '{"annotated_sentence":"<skill>SQL / SQL skills ."}',
        ):
            with self.subTest(content=content), self.assertRaises((ValueError, TypeError)):
                skill_spans.parse_stage3_with_annotation(content, sentence)[0]


    def test_prompts_put_output_checks_after_examples_and_target_last(self) -> None:
        prompt = self.prompt_record()
        trf_stage1 = trf_core.build_prompts(
            {"idx": 1, "sentence": "Use SQL", "query_decision": {"status": "negative", "spans": []}}, {"demonstrations": []}
        )["stage1"]
        self.assertEqual(prompt["prompts"]["stage1"], trf_stage1)
        self.assertIn("preliminary Skill annotation", prompt["prompts"]["stage1"])
        stage2 = prompt["prompts"]["stage2"]
        self.assertLess(stage2.index("Example 2:"), stage2.index("Output check:"))
        self.assertIn("Rate example IDs 1 through 2 exactly once", stage2)
        self.assertIn("at most 16 words", stage2)
        self.assertEqual(prompt["max_reason_words"], 16)
        self.assertIn("Put all explanation text inside reason, never in a key", stage2)
        self.assertNotIn("source_id", stage2)
        self.assertNotIn("demo_idx", stage2)
        self.assertTrue(stage2.endswith("Check the keys and IDs silently before sending."))
        stage3 = prompt["prompts"]["stage3"]
        self.assertIn("never repeat a shared word", stage3)
        self.assertIn("Revise the initial assessment", stage3)
        self.assertIn("without a hard score cutoff", stage3)
        self.assertIn("by example_id", stage3)
        self.assertIn("exactly one field, annotated_sentence", stage3)
        self.assertIn("including spaces before punctuation", stage3)
        self.assertTrue(stage3.endswith('Target sentence: "Use SQL"'))
        self.assertNotIn('"has_skill":true,"annotated_sentence"', stage3)
        self.assertEqual(stage3, helpful_core.build_prompts(
            prompt, {"demonstrations": []}
        )["prompts"]["stage3"])
        with self.assertRaisesRegex(ValueError, "invalid fields"):
            helpful_core.parse_stage2(json.dumps({"helpfulness": [
                {"example_id": 1, "score": 4, "reason": "Relevant", "source_id": 1},
                {"example_id": 2, "score": 3, "reason": "Somewhat relevant"},
            ]}), prompt["example_id_map"])

    def test_resume_float_tolerance(self) -> None:
        self.assertTrue(helpful_runner._same_inputs(
            {"similarity": 0.5797420011412071}, {"similarity": 0.5797420011412063}
        ))
        self.assertFalse(helpful_runner._same_inputs(
            {"similarity": 0.58}, {"similarity": 0.57}
        ))
        self.assertFalse(helpful_runner._same_inputs(
            {"sentence": "original"}, {"sentence": "changed"}
        ))


    def test_empty_examples_continue_both_online_stages(self) -> None:
        evidence = {"demonstrations": []}
        prepared = helpful_core.build_prompts(
            {"idx": 9, "sentence": "No skill here", "query_decision": {"status": "negative", "spans": []}}, evidence
        )
        prompt = {"idx": 9, "sentence": "No skill here", "retrieval": evidence, **prepared,
                  "query_decision": {"status": "negative", "spans": []}}
        client = FakeClient([
            '{"helpfulness":[]}',
            '{"annotated_sentence":"No skill here"}',
        ])
        result = run_conversation(client, prompt, {"temperature": 0, "max_tokens": 100})
        self.assertEqual(result["prediction"], {"has_skill": False, "spans": []})
        self.assertEqual([len(history) for history in client.histories], [1, 3])
        self.assertIn("No examples are available.", client.histories[1][0]["content"])
        self.assertNotIn("No examples are available.", result["stage3_prompt"])
        self.assertIn('Return exactly {"helpfulness":[]}.', prompt["prompts"]["stage2"])

    def test_new_stage3_matches_trf_parser_for_repeated_words(self) -> None:
        sentence = "SQL and SQL"
        evidence = {"demonstrations": []}
        prepared = helpful_core.build_prompts({"idx": 9, "sentence": sentence, "query_decision": {"status": "negative", "spans": []}}, evidence)
        prompt = {"idx": 9, "sentence": sentence, "retrieval": evidence, **prepared,
                  "query_decision": {"status": "negative", "spans": []}}
        answer = '{"annotated_sentence":"<skill>SQL</skill> and <skill>SQL</skill>"}'
        result = run_conversation(FakeClient([
            '{"helpfulness":[]}', answer,
        ]), prompt, {"temperature": 0, "max_tokens": 100})
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["prediction"],
                         skill_spans.parse_stage3_with_annotation(answer, sentence)[0])
        self.assertEqual([(span["start"], span["end"])
                          for span in result["prediction"]["spans"]],
                         [(0, 3), (8, 11)])

    def test_stage3_spacing_example_preserves_original_period(self) -> None:
        sentence = "supervision of Ph.D ."
        valid = '{"annotated_sentence":"<skill>supervision of Ph.D</skill> ."}'
        self.assertEqual(skill_spans.parse_stage3_with_annotation(valid, sentence)[0]["spans"],
                         [{"text": "supervision of Ph.D", "start": 0, "end": 19}])
        with self.assertRaisesRegex(ValueError, "insertion or deletion"):
            skill_spans.parse_stage3_with_annotation('{"annotated_sentence":"<skill>supervision of Ph.D.</skill>"}',
                sentence,
            )[0]

    def test_consensus_context_and_stage3_prediction(self) -> None:
        prompt = self.prompt_record()
        self.assertIn("self-annotation consensus",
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
        self.assertNotIn('<score from Stage 2>', prompt["prompts"]["stage3"])
        stage2_response = json.dumps({"helpfulness": [
            {"example_id": 2, "score": 2, "reason": 'Less "relevant"'},
            {"example_id": 1, "score": 5, "reason": "Shows SQL"},
        ]})
        responses = [
            stage2_response,
            '{"annotated_sentence":"Use <skill>SQL</skill>"}',
        ]
        client = FakeClient(responses)
        result = run_conversation(client, prompt, {"temperature": 0, "max_tokens": 100})
        self.assertEqual(result["status"], "complete")
        self.assertFalse(result["parsed"]["stage1"]["has_skill"])
        self.assertEqual(result["parsed"]["stage1"]["validation_status"], "valid")
        self.assertEqual(result["prediction"]["spans"], [{"text": "SQL", "start": 4, "end": 7}])
        self.assertEqual([len(history) for history in client.histories], [1, 3])
        self.assertIn('Preliminary annotation: {"has_skill": false, "skills": []}', client.histories[0][0]["content"])
        self.assertEqual(client.histories[1][1]["content"], responses[0])
        self.assertEqual(result["parsed"]["stage2"]["helpfulness"][0]["score"], 5)
        actual = client.histories[1][2]["content"]
        self.assertEqual(actual, result["stage3_prompt"])
        self.assertEqual(actual, prompt["prompts"]["stage3"])
        self.assertEqual(client.histories[1][0]["content"], prompt["prompts"]["stage1"] + "\n\n" + stage2_prompt)
        self.assertEqual(client.histories[1][1]["role"], "assistant")
        for text in ("SQL and SQL", "No explicit skill", "Pseudo-label:", "Shows SQL",
                     "Less", "Example 1", "helpfulness=", "Reason:"):
            self.assertNotIn(text, actual)
        self.assertNotIn('demo_idx=', actual)
        self.assertNotIn('annotated_sentence":"SQL', actual)

    def test_missing_decision_cannot_trigger_a_blind_request(self) -> None:
        prompt = self.prompt_record()
        prompt.pop("query_decision")
        client = FakeClient([])
        with self.assertRaisesRegex(ValueError, "query decision"):
            run_conversation(client, prompt, {"temperature": 0, "max_tokens": 100})
        self.assertEqual(client.histories, [])

    def test_stage3_rejects_extra_field_and_keeps_null_prediction(self) -> None:
        client = FakeClient([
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
        invalid = FakeClient(['{"helpfulness":[]}', '{}'])
        result = run_conversation(invalid, prompt, generation)
        self.assertEqual((result["status"], result["error"]["stage"]),
                         ("format_error", "stage2"))
        self.assertEqual(result["responses"]["stage2"]["content"], '{"helpfulness":[]}')
        self.assertIsNone(result["prediction"])
        self.assertIsNone(result["stage3_prompt"])
        self.assertEqual(len(invalid.histories), 1)
        failing = FakeClient([], fail_at=1)
        result = run_conversation(failing, prompt, generation)
        self.assertEqual((result["status"], result["error"]["stage"]),
                         ("request_error", "stage2"))
        self.assertIsNotNone(result["responses"]["stage1"])
        self.assertIsNone(result["prediction"])
        self.assertIsNone(result["stage3_prompt"])
        stage3_failure = FakeClient([
            '{"helpfulness":[{"example_id":1,"score":5,"reason":"SQL"},'
            '{"example_id":2,"score":2,"reason":"Other"}]}',
        ], fail_at=2)
        result = run_conversation(stage3_failure, prompt, generation)
        self.assertEqual((result["status"], result["error"]["stage"]),
                         ("request_error", "stage3"))
        self.assertEqual(prompt["prompts"]["stage3"], result["stage3_prompt"])

    def test_runner_resume_and_split_outputs_without_trf_files(self) -> None:
        from common.io_utils import atomic_write_jsonl, sha256_json
        from common.run_contract import baseline_prompts, inference_inputs, published_result

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = SharedRetrievalTests().make_fixture(root)
            inputs = retrieval_core.load_inputs(paths)
            snapshot_root = root / "output/demo_retrieval/shared"
            snapshot.save_snapshot(snapshot_root, inputs, parameters={
                "neighbors": 50, "examples": 16, "ranking_rule": "exact_votes"
            }, sources=paths)
            argv = ["--run-id", "fake", "--test-set", str(paths["query_input"]),
                    "--query-decisions", str(publish_targets(paths["query_input"])),
                    "--retrieval-input", str(snapshot_root)]
            bad = FakeClient(['{"helpfulness":[]}', '{}'])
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
                    '{"helpfulness":[{"example_id":1,"score":5,"reason":"SQL"},'
                    '{"example_id":2,"score":2,"reason":"Other"}]}',
                    '{"annotated_sentence":"Use <skill>SQL</skill>"}',
                ])
                second = helpful_runner.run(helpful_runner.parse_args([*argv, "--resume"]),
                                            client_factory=lambda **_: good)
            self.assertEqual(second["statuses"], {"complete": 1})
            self.assertEqual(good.call_parameters, [(0.0, 4096)] * 2)
            self.assertEqual(len(read_jsonl(run_root / "attempts.jsonl")), 2)
            template = load_json(run_root / "prompts/records.json")[0]
            actual_prompt = read_jsonl(run_root / "prompts.jsonl")[0]["prompts"]["stage3"]
            self.assertEqual(template["prompts"]["stage3"], actual_prompt)
            self.assertNotIn("Pseudo-label:", actual_prompt)
            self.assertNotIn("<score from Stage 2>", actual_prompt)
            self.assertEqual(actual_prompt, good.histories[1][2]["content"])
            process = read_jsonl(run_root / "process.jsonl")[0]
            self.assertEqual(process["example_id_map"], [
                {"example_id": 1, "demo_idx": 1}, {"example_id": 2, "demo_idx": 2}
            ])
            self.assertEqual(process["parsed"]["stage2"]["helpfulness"][0]["score"], 5)
            self.assertEqual(process["retrieval_source"]["mode"], "snapshot")
            self.assertNotIn("ranking_version", template)
            self.assertNotIn("ranking_version", process)
            manifest = load_json(run_root / "manifest.json")
            self.assertNotIn("ranking_version", manifest["settings"]["retrieval"])
            self.assertEqual(baseline_prompts(run_root, manifest), [template])
            self.assertEqual(published_result(run_root, manifest, "process.jsonl")[template["idx"]], process)
            self.assertEqual(read_jsonl(run_root / "predictions.jsonl")[0]["prediction"],
                             {"has_skill": True,
                              "spans": [{"text": "SQL", "start": 4, "end": 7}]})
            self.assertEqual(load_json(run_root / "summary.json")["usage_all_attempts"]
                             ["total_tokens"], 15)

            template["ranking_version"] = "skill-trf-ranking-v2"
            write_json(run_root / "prompts/records.json", [template])
            manifest["input_sha256"] = sha256_json(inference_inputs([template]))
            with self.assertRaisesRegex(ValueError, "Helpfulness prompt fields"):
                baseline_prompts(run_root, manifest)
            process["ranking_version"] = "skill-trf-ranking-v2"
            atomic_write_jsonl(run_root / "process.jsonl", [process])
            manifest["results_sha256"]["process.jsonl"] = sha256_json([process])
            with self.assertRaisesRegex(ValueError, "Helpfulness process fields"):
                published_result(run_root, manifest, "process.jsonl")

    def test_unmatched_queries_require_their_own_decisions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = SharedRetrievalTests().make_fixture(root)
            inputs = retrieval_core.load_inputs(paths)
            snapshot_root = root / "shared"
            snapshot.save_snapshot(snapshot_root, inputs, parameters={
                "neighbors": 50, "examples": 16, "ranking_rule": "exact_votes"
            }, sources=paths)
            argv = ["--run-id", "missing", "--test-set", str(paths["query_input"]),
                    "--retrieval-input", str(snapshot_root)]
            with patch.object(helpful_runner, "PROJECT_ROOT", root), patch.object(
                helpful_runner, "require_credentials", side_effect=AssertionError("no requests")
            ):
                with self.assertRaisesRegex(ValueError, "--query-decisions"):
                    helpful_runner.run(helpful_runner.parse_args(argv))
            self.assertFalse((root / "output/helpfulness_inference/missing").exists())

    def test_completed_resume_does_not_render_stage3(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = SharedRetrievalTests().make_fixture(root)
            inputs = retrieval_core.load_inputs(paths)
            snapshot_root = root / "output/demo_retrieval/shared"
            snapshot.save_snapshot(snapshot_root, inputs, parameters={
                "neighbors": 50, "examples": 16, "ranking_rule": "exact_votes"
            }, sources=paths)
            argv = ["--run-id", "legacy", "--test-set", str(paths["query_input"]),
                    "--query-decisions", str(publish_targets(paths["query_input"])),
                    "--retrieval-input", str(snapshot_root)]
            client = FakeClient([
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
                before = manifest_path.read_bytes()
                with patch.object(helpful_core, "build_stage3_prompt", side_effect=AssertionError("re-render")):
                    resumed = helpful_runner.run(helpful_runner.parse_args([*argv, "--resume"]))
                self.assertEqual(resumed["statuses"], {"complete": 1})
                self.assertEqual(manifest_path.read_bytes(), before)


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
                    "--query-decisions", str(publish_targets(paths["query_input"])),
                    "--retrieval-input", str(snapshot_root)]
            client = FakeClient([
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
                self.assertEqual(client.call_parameters, [(0.0, 2048)] * 2)
                resumed = helpful_runner.run(helpful_runner.parse_args(["--run-id", "tokens", "--resume"]))
                self.assertEqual(resumed["statuses"], {"complete": 1})
                with self.assertRaisesRegex(ValueError, "settings differ"):
                    helpful_runner.run(helpful_runner.parse_args([*base, "--max-tokens", "4096", "--resume"]))

    def test_resume_keeps_explicit_decisions_despite_newer_self_annotation_runs(self) -> None:
        import shutil
        import subprocess
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = SharedRetrievalTests().make_fixture(root)
            initial_decisions = root / "output/self_annotator/aaa-initial/selected/decisions.jsonl"
            initial_decisions.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(paths["decisions"], initial_decisions)
            publish_dated_decisions(initial_decisions, completed_at="2025-01-01T00:00:00Z")
            client = FakeClient([
                '{"helpfulness":[{"example_id":1,"score":5,"reason":"SQL"},'
                '{"example_id":2,"score":2,"reason":"Other"}]}',
                '{"annotated_sentence":"Use <skill>SQL</skill>"}',
            ], fail_at=2)
            with patch.object(helpful_runner, "PROJECT_ROOT", root), patch.dict(
                "os.environ", {"DASHSCOPE_API_KEY": "fake",
                               "DASHSCOPE_BASE_URL": "https://example.invalid"}
            ):
                first = helpful_runner.run(
                    helpful_runner.parse_args([
                        "--run-id", "fixed-dec",
                        "--query-decisions", str(publish_targets(paths["query_input"])),
                        "--example-set", str(paths["demo_input"]),
                        "--test-set", str(paths["query_input"]),
                        "--decisions", str(initial_decisions),
                        "--demo-embeddings", str(paths["demo_embeddings"]),
                        "--query-embeddings", str(paths["query_embeddings"]),
                    ]),
                    client_factory=lambda **_: client,
                )
                self.assertEqual(first["statuses"], {"request_error": 1})
                newer_decisions = root / "output/self_annotator/zzz-newer/selected/decisions.jsonl"
                newer_decisions.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(paths["decisions"], newer_decisions)
                publish_dated_decisions(newer_decisions, completed_at="2099-01-01T00:00:00Z")
                retry = FakeClient([
                    '{"helpfulness":[{"example_id":1,"score":5,"reason":"SQL"},'
                    '{"example_id":2,"score":2,"reason":"Other"}]}',
                    '{"annotated_sentence":"Use <skill>SQL</skill>"}',
                ])
                second = helpful_runner.run(
                    helpful_runner.parse_args(["--run-id", "fixed-dec", "--resume"]),
                    client_factory=lambda **_: retry,
                )
                self.assertEqual(second["statuses"], {"complete": 1})

            shell = shutil.which("pwsh") or shutil.which("powershell")
            if shell:
                capture = root / "capture.ps1"
                capture.write_text("$args | ConvertTo-Json -Compress\n$global:LASTEXITCODE = 0\n")
                for script_rel, parser in (
                    ("scripts/trf_inference/run.ps1", trf_runner.parse_args),
                    ("scripts/helpfulness_inference/run.ps1", helpful_runner.parse_args),
                ):
                    script = PROJECT_ROOT / script_rel
                    proc = subprocess.run(
                        [shell, "-NoProfile", "-NonInteractive", "-File", str(script),
                         "-RunId", "resumed-only", "-Resume", "-PythonExecutable", str(capture)],
                        capture_output=True, text=True, check=True,
                    )
                    parsed = parser(json.loads(proc.stdout)[1:])
                    self.assertTrue(parsed.resume)
                    self.assertIsNone(parsed.query_input)
                    proc = subprocess.run(
                        [shell, "-NoProfile", "-NonInteractive", "-File", str(script),
                         "-RunId", "test", "-TestSet", "queries", "-RetrievalInput", "snapshot",
                         "-QueryDecisions", "targets/selected/decisions.jsonl",
                         *(["-TrfInput", "words", "-TrfEmbeddings", "vectors"] if parser is trf_runner.parse_args else []),
                         "-PythonExecutable", str(capture)],
                        capture_output=True, text=True, check=True,
                    )
                    parsed = parser(json.loads(proc.stdout)[1:])
                    self.assertEqual(parsed.query_decisions, "targets/selected/decisions.jsonl")
                    bad = subprocess.run(
                        [shell, "-NoProfile", "-NonInteractive", "-File", str(script),
                         "-RunId", "resumed-only", "-Resume", "-Workers", "1.5",
                         "-PythonExecutable", str(capture)],
                        capture_output=True, text=True,
                    )
                    self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
