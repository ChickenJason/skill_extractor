"""Offline integration tests. All sources, predictions and clients are local fixtures."""

from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

CODE_ROOT = Path(__file__).resolve().parents[1] / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from tests.run_fixtures import header, inference_source, publish_results, with_extra_field
from common.io_utils import atomic_write_json, atomic_write_jsonl, load_json, read_jsonl
from fusion_agent import runner

SENTENCE = "Use SQL and SQL in data analysis ."
FIRST = (4, 7)
SECOND = (12, 15)
LONG = (19, 32)
SHORT = (24, 32)
SECRET = "not-a-real-key"


def prediction(*intervals):
    return {"has_skill": bool(intervals), "spans": [
        {"text": SENTENCE[a:b], "start": a, "end": b} for a, b in intervals]}


def response(sentence=SENTENCE):
    return {"content": json.dumps({"annotated_sentence": sentence}),
            "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25,
                      "cached_tokens": 8}}


class FusionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.project = Path(temporary.name)
        self.root = self.project / "output/fusion_agent/one"
        self.config = self.project / "sources.json"
        self.paths = {}
        self.client = Mock()
        self.client.chat.return_value = response()
        self.factory = Mock(return_value=self.client)
        self.credentials = Mock(return_value=(SECRET, "https://invalid.local"))
        for name, value in (("PROJECT_ROOT", self.project),
                            ("require_credentials", self.credentials)):
            hook = patch.object(runner, name, value)
            hook.start()
            self.addCleanup(hook.stop)
        self.baselines([prediction(FIRST)], [prediction(SECOND)])

    def configure(self, branch, root):
        self.paths[branch] = str(root.relative_to(self.project))
        atomic_write_json(self.config, self.paths)

    def write_predictions(self, root, values, indices=None):
        indices = list(range(1, len(values) + 1)) if indices is None else indices
        atomic_write_jsonl(root / "predictions.jsonl", [
            {"idx": idx, "sentence": SENTENCE, "prediction": value, "gold": "NEVER_SEND"}
            for idx, value in zip(indices, values, strict=True)])
        atomic_write_jsonl(root / "statuses.jsonl", [
            {"idx": idx, "status": "complete" if value is not None else "format_error"}
            for idx, value in zip(indices, values, strict=True)])

        if (root / "manifest.json").exists():
            publish_results(root)

    def settings(self, name):
        return {
            "model": {"name": name, "enable_thinking": False, "structured_output": True},
            "generation": {"temperature": 0.8, "max_tokens": 777, "max_retries": 2,
                           "timeout_seconds": 52},
        }

    def baselines(self, trf, helpfulness):
        for branch, values in (("trf", trf), ("helpfulness", helpfulness)):
            root = self.project / "sources" / (branch + "_inference")
            atomic_write_json(root / "manifest.json", {
                **header(branch=branch), "run_id": root.name,
                "provider": {"resolved": "openai" if branch == "trf" else "qwen"},
                "settings": {**inference_source(branch), **self.settings(branch + "-model")},
            })
            self.write_predictions(root, values)
            self.configure(branch, root)

    def enhanced(self, branch, mode, values):
        root = self.project / "sources" / f"{branch}_{mode}"
        manifest = {
            **header(mode, branch), "run_id": root.name, "settings": self.settings(root.name),
            "sources": {branch: {"path": "unavailable/baseline"}},
            "provider": {"resolved": "qwen"},
        }
        if mode == "self_reflection":
            manifest["settings"].update(variant=mode, scope="all", limit=None, reflection_rounds=1,
                                        reflection_workspace="latest")
        atomic_write_json(root / "input_snapshot.json", {"records": []})
        atomic_write_json(root / "manifest.json", manifest)
        self.write_predictions(root / (mode + "_all"), values)
        if mode == "multi_sample":
            from tests.run_fixtures import publish_sampling_fixture
            publish_sampling_fixture(root, branch, manifest)
        publish_results(root)
        return root

    def interaction(self, trf, helpfulness):
        root = self.project / "sources" / "both"
        branches = {"trf": trf, "helpfulness": helpfulness}
        atomic_write_json(root / "manifest.json", {
            **header("bidirectional"), "run_id": root.name, "provider": {"resolved": "openai"},
            "sources": {b: {"path": f"unavailable/{b}", "run_id": b} for b in branches},
            "settings": {"interaction_rounds": 1, "limit": None, "interaction_workspace": "latest",
                         "branches": {b: self.settings(f"{b}_both") for b in branches}},
        })
        atomic_write_json(root / "input_snapshot.json", {"records": []})
        for branch, values in branches.items():
            self.write_predictions(root / branch, values)
            (root / branch / "statuses.jsonl").unlink()
        atomic_write_jsonl(root / "statuses.jsonl", [
            {"idx": idx, "status": "complete" if value is not None else "skipped_source_invalid"}
            for idx, value in enumerate(trf, 1)])
        publish_results(root)
        return root

    def run_agent(self, *options, run_id="one"):
        cli = ["--run-id", run_id, *options]
        if "--resume" not in options:
            cli += ["--sources-config", "sources.json"]
        return runner.run(runner.parse_args(cli), client_factory=self.factory)

    def preview_records(self, *options):
        result = self.run_agent("--preview", *options)
        return load_json(Path(result["preview_root"]) / "input_snapshot.json")["records"]

    def test_example_config_and_snapshot(self):
        config = load_json(CODE_ROOT.parent / "config/fusion_sources.example.json")
        self.assertEqual(set(config), {"trf", "helpfulness"})
        self.assertTrue(all(value.strip() for value in config.values()))
        record, = self.preview_records()
        root = self.root.parent / ".previews/one"
        manifest = load_json(root / "manifest.json")
        self.assertTrue({"schema_version", "parser_version"}.isdisjoint(manifest))
        self.assertTrue({"template_sha256", "prompts_sha256"}.isdisjoint(manifest))
        self.assertEqual(set(load_json(root / "input_snapshot.json")), {"records"})
        self.assertEqual(set(manifest["sources"]), set(self.paths))
        self.assertEqual(record["source_statuses"], {"trf": "complete", "helpfulness": "complete"})
        self.assertEqual(set(record), {"idx", "sentence", "predictions", "source_statuses"})
        self.assertEqual(read_jsonl(root / "statuses.jsonl")[0]["missing_sources"], {})

    def test_all_16_pairs_same_predictions_identical_messages(self):
        # No parent runs, conversations or sampling checkpoints at the declared paths.
        modes = ("inference", "multi_sample", "self_reflection", "bidirectional")
        shared = self.interaction([prediction(FIRST)], [prediction(SECOND)])
        roots = {}
        for branch, span in (("trf", FIRST), ("helpfulness", SECOND)):
            roots[branch] = {
                "inference": self.project / self.paths[branch],
                "multi_sample": self.enhanced(branch, "multi_sample", [prediction(span)]),
                "self_reflection": self.enhanced(branch, "self_reflection", [prediction(span)]),
                "bidirectional": shared,
            }
        original = None
        for trf, helpfulness in product(modes, repeat=2):
            with self.subTest(trf=trf, helpfulness=helpfulness):
                self.configure("trf", roots["trf"][trf])
                self.configure("helpfulness", roots["helpfulness"][helpfulness])
                preview = self.run_agent("--preview", run_id=trf + "-" + helpfulness)
                self.assertEqual(preview["planned_logical_calls"], 1)
                root = Path(preview["preview_root"])
                manifest = load_json(root / "manifest.json")
                for branch, mode in (("trf", trf), ("helpfulness", helpfulness)):
                    source = manifest["sources"][branch]
                    self.assertEqual(source["mode"], mode)
                    fields = {"mode", "path", "run_id"}
                    if mode == "multi_sample":
                        fields.update({"settings", "config_sha256", "input_sha256", "results_sha256"})
                    self.assertEqual(set(source), fields)
                    self.assertEqual(source["path"], str(roots[branch][mode].resolve()))
                    self.assertEqual(source["run_id"], roots[branch][mode].name)
                    self.assertNotIn("sampling_version", source)
                expected = {"inference": "trf-model", "bidirectional": "trf_both"}.get(
                    trf, f"trf_{trf}")
                self.assertEqual(manifest["settings"]["model"]["name"], expected)
                self.assertEqual(manifest["settings"]["generation"]["temperature"], 0)
                provider = "openai" if trf in ("inference", "bidirectional") else "qwen"
                self.assertEqual(manifest["provider"]["resolved"], provider)
                messages = read_jsonl(root / "prompts.jsonl")[0]["messages"]
                if original is None:
                    original = messages
                self.assertEqual(messages, original)
                self.assertEqual(json.loads(messages[1]["content"].splitlines()[-1]), {
                    "sentence": SENTENCE, "TRF": prediction(FIRST)["spans"],
                    "Helpfulness": prediction(SECOND)["spans"]})
        self.credentials.assert_not_called()
        self.factory.assert_not_called()

    def test_mixed_pair_only_reads_selected_results(self):
        trf = self.enhanced("trf", "self_reflection", [prediction(LONG)])
        peer = self.enhanced("helpfulness", "multi_sample", [prediction(FIRST, SHORT)])
        self.configure("trf", trf)
        self.configure("helpfulness", peer)
        self.run_agent()
        self.credentials.assert_called_once_with("qwen")
        self.assertEqual(self.factory.call_args.kwargs["settings"].chat_model, trf.name)
        messages = self.client.chat.call_args.args[0]
        self.assertEqual(json.loads(messages[1]["content"].splitlines()[-1]), {
            "sentence": SENTENCE, "TRF": prediction(LONG)["spans"],
            "Helpfulness": prediction(FIRST, SHORT)["spans"]})

    def test_only_requested_bidirectional_branch_is_read(self):
        shared = self.interaction([prediction(SHORT)], [prediction(LONG)])
        (shared / "trf/predictions.jsonl").unlink()
        self.configure("helpfulness", shared)
        record, = self.preview_records()
        self.assertEqual(record["predictions"], {"trf": prediction(FIRST)["spans"],
                                                "helpfulness": prediction(LONG)["spans"]})

    def test_same_answer_keeps_both_experts_and_repeated_offsets(self):
        self.baselines([prediction(SECOND, FIRST)], [prediction(FIRST, SECOND)])
        record, = self.preview_records()
        spans = prediction(FIRST, SECOND)["spans"]
        self.assertEqual(record["predictions"], {"trf": spans, "helpfulness": spans})

    def test_union_of_indices_and_missing_versus_failed(self):
        self.write_predictions(self.project / self.paths["trf"], [None, prediction(), None],
                               indices=[5, 3, 1])
        self.write_predictions(self.project / self.paths["helpfulness"], [None, prediction(FIRST)],
                               indices=[5, 1])
        result = self.run_agent()
        self.assertEqual(result["statuses"], {"complete": 2, "skipped_source_invalid": 1})
        self.assertEqual(result["planned_logical_calls"], 2)
        self.assertEqual(self.client.chat.call_count, 2)
        statuses = read_jsonl(self.root / "statuses.jsonl")
        self.assertEqual([row["idx"] for row in statuses], [1, 3, 5])
        self.assertEqual(statuses[0]["missing_sources"], {"trf": "format_error"})
        self.assertEqual(statuses[1]["missing_sources"], {"helpfulness": "missing"})
        self.assertEqual(statuses[2]["status"], "skipped_source_invalid")
        prompts = read_jsonl(self.root / "prompts.jsonl")
        self.assertIsNone(json.loads(prompts[0]["messages"][1]["content"].splitlines()[-1])["TRF"])
        self.assertEqual(json.loads(prompts[1]["messages"][1]["content"].splitlines()[-1]),
                         {"sentence": SENTENCE, "TRF": [], "Helpfulness": None})
        self.assertEqual(prompts[2]["messages"], [])
        self.assertIsNone(read_jsonl(self.root / "predictions.jsonl")[-1]["prediction"])

    def test_limit_applies_after_sorted_union_including_helpfulness_only(self):
        self.write_predictions(self.project / self.paths["trf"], [prediction(FIRST)], indices=[7])
        record, = self.preview_records("--limit", "1")
        self.assertEqual(record["idx"], 1)
        self.assertEqual(record["predictions"],
                         {"trf": None, "helpfulness": prediction(SECOND)["spans"]})
        self.assertEqual(record["source_statuses"], {"trf": "missing", "helpfulness": "complete"})

    def test_empty_index_set_on_one_side_keeps_the_other_experts_rows(self):
        self.baselines([], [prediction(), prediction(FIRST)])
        records = self.preview_records()
        self.assertEqual([row["idx"] for row in records], [1, 2])
        self.assertEqual(records[0]["predictions"], {"trf": None, "helpfulness": []})
        self.assertEqual(records[1]["source_statuses"], {"trf": "missing", "helpfulness": "complete"})
        self.baselines([], [])
        with self.assertRaisesRegex(ValueError, "no sentences"):
            self.run_agent()
        self.credentials.assert_not_called()

    def test_no_skill_and_positive_answer_are_both_present(self):
        self.baselines([prediction()], [prediction(LONG)])
        result = self.run_agent()
        self.assertEqual(result["partial_inputs"], 0)
        messages = self.client.chat.call_args.args[0]
        self.assertEqual(json.loads(messages[1]["content"].splitlines()[-1]), {
            "sentence": SENTENCE, "TRF": [], "Helpfulness": prediction(LONG)["spans"]})

    def test_unpublished_sampling_does_not_use_available_baseline(self):
        root = self.enhanced("trf", "multi_sample", [None])
        self.configure("trf", root)
        atomic_write_jsonl(root / "multi_sample_all/statuses.jsonl",
                           [{"idx": 1, "status": "pending"}])
        publish_results(root)
        with self.assertRaises(ValueError):
            self.preview_records()
        self.credentials.assert_not_called()

    def test_sampling_missing_and_explicit_negatives(self):
        for branch, values in (("trf", [None, None, None, prediction()]),
                               ("helpfulness", [prediction(FIRST), None, prediction(), prediction()])):
            self.configure(branch, self.enhanced(branch, "multi_sample", values))
        result = self.run_agent()
        self.assertEqual(result["planned_logical_calls"], 3)
        self.assertEqual(result["partial_inputs"], 3)
        self.assertEqual(self.client.chat.call_count, 3)
        rows = load_json(self.root / "input_snapshot.json")["records"]
        self.assertEqual(rows[2]["predictions"], {"trf": None, "helpfulness": []})
        self.assertEqual(rows[2]["source_statuses"]["trf"], "technical_error")
        self.assertEqual(rows[1]["sampling_evidence"]["trf"]["no_prediction_reason"],
                         "no_valid_sample_or_baseline")
        self.assertEqual(read_jsonl(self.root / "statuses.jsonl")[1]["status"], "skipped_source_invalid")
        self.run_agent("--resume")
        self.assertEqual(self.client.chat.call_count, 3)

    def test_t23_partially_failed_sampling_is_evidence_and_unselected_is_missing(self):
        root = self.enhanced("trf", "multi_sample", [prediction(FIRST)])
        self.configure("trf", root)
        self.configure("helpfulness", self.enhanced("helpfulness", "multi_sample", [None, prediction()]))
        group = root/"multi_sample_all"
        audit, = read_jsonl(group/"voting_audit.jsonl")
        audit.update(invalid_votes=1)
        atomic_write_jsonl(group/"voting_audit.jsonl", [audit])
        atomic_write_jsonl(group/"statuses.jsonl", [{"idx": 1, "status": "complete", "has_errors": True}])
        manifest = load_json(root/"manifest.json")
        manifest["settings"]["samples"] = 2
        manifest["status"] = "completed_with_errors"
        atomic_write_json(root/"manifest.json", manifest)
        publish_results(root)
        before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
        preview = self.run_agent("--preview")
        self.assertEqual(preview["planned_logical_calls"], 2)
        self.assertEqual(preview["partial_inputs"], 2)
        first, second = load_json(Path(preview["preview_root"])/"input_snapshot.json")["records"]
        self.assertEqual(first["source_statuses"], {"trf": "complete", "helpfulness": "technical_error"})
        self.assertEqual(second["source_statuses"], {"trf": "missing", "helpfulness": "complete"})
        self.assertEqual(second["predictions"], {"trf": None, "helpfulness": []})
        self.factory.assert_not_called()
        self.assertEqual(before, {p: p.read_bytes() for p in root.rglob("*") if p.is_file()})

    def test_t30_sampling_audit_required_before_creating_fusion(self):
        for kind in ("unpublished", "old", "missing", "changed", "reason", "eligibility"):
            with self.subTest(kind=kind):
                source = self.enhanced("trf", "multi_sample", [None])
                self.configure("trf", source)
                audit = source / "multi_sample_all/voting_audit.jsonl"
                manifest = load_json(source/"manifest.json")
                if kind in ("unpublished", "old"):
                    manifest.update({"status": "running"} if kind == "unpublished" else {"voting_version": "old"})
                    atomic_write_json(source/"manifest.json", manifest)
                elif kind == "missing":
                    audit.rename(source/"unused.jsonl")
                else:
                    row, = read_jsonl(audit)
                    if kind == "eligibility":
                        row["baseline_eligible"] = True
                    else:
                        row["no_prediction_reason"] = "unverified"
                    atomic_write_jsonl(audit, [row])
                    if kind != "changed":
                        publish_results(source)
                before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
                with self.assertRaises((ValueError, FileNotFoundError)):
                    self.run_agent()
                self.assertFalse(self.root.exists())
                self.assertEqual(before, {p: p.read_bytes() for p in source.rglob("*") if p.is_file()})
        self.factory.assert_not_called()
        self.credentials.assert_not_called()

    def test_sampling_source_and_frozen_copy_reject_retired_consensus_field(self):
        from common.run_contract import checkpoint_identity

        source = self.enhanced("trf", "multi_sample", [None])
        self.configure("trf", source)
        path = source / "manifest.json"
        original = load_json(path)
        invalid = load_json(path)
        invalid["settings"]["consensus_schema"] = "skill-span-exact-first-v2"
        invalid["config_sha256"] = checkpoint_identity(invalid)
        atomic_write_json(path, invalid)
        with self.assertRaisesRegex(ValueError, "consensus_schema"):
            self.run_agent()
        self.credentials.assert_not_called()
        self.assertFalse(self.root.exists())
        atomic_write_json(path, original)
        self.run_agent()
        path = self.root / "manifest.json"
        frozen = load_json(path)
        self.assertNotIn("consensus_schema", frozen["sources"]["trf"]["settings"])
        frozen["sources"]["trf"]["settings"]["consensus_schema"] = "skill-span-exact-first-v2"
        frozen["config_sha256"] = checkpoint_identity(frozen)
        atomic_write_json(path, frozen)
        self.credentials.reset_mock()
        with self.assertRaisesRegex(ValueError, "consensus_schema"):
            self.run_agent("--resume")
        self.credentials.assert_not_called()

    def test_t30_resume_verifies_sampling_evidence_without_parents(self):
        from common.run_contract import checkpoint_identity
        source = self.enhanced("trf", "multi_sample", [None])
        self.configure("trf", source)
        self.run_agent()
        source.rename(self.project/"archived")
        self.run_agent("--resume")
        self.assertEqual(self.client.chat.call_count, 1)
        self.credentials.reset_mock()
        manifest = load_json(self.root/"manifest.json")
        manifest["sources"]["trf"]["voting_version"] = "obsolete"
        manifest["config_sha256"] = checkpoint_identity(manifest)
        atomic_write_json(self.root/"manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "voting_version"):
            self.run_agent("--resume")
        self.credentials.assert_not_called()

    def test_all_invalid_needs_no_credentials_even_on_resume(self):
        self.baselines([None], [None])
        for options in ([], ["--resume"]):
            result = self.run_agent(*options)
            self.assertEqual(result["planned_logical_calls"], 0)
            self.assertEqual(result["statuses"], {"skipped_source_invalid": 1})
        self.credentials.assert_not_called()
        self.factory.assert_not_called()

    def test_unanimous_empty_is_a_valid_request(self):
        self.baselines([prediction()], [prediction()])
        result = self.run_agent()
        self.assertEqual(result["planned_logical_calls"], 1)
        self.assertEqual(self.client.chat.call_count, 1)
        record = load_json(self.root / "input_snapshot.json")["records"][0]
        self.assertEqual(record["predictions"], {"trf": [], "helpfulness": []})
        self.assertEqual(read_jsonl(self.root / "predictions.jsonl")[0]["prediction"], prediction())

    def test_baselines_only_single_call_and_new_span(self):
        self.client.chat.return_value = response("Use SQL and SQL in <skill>data analysis</skill> .")
        result = self.run_agent()
        self.assertEqual(result["status"], "completed")
        self.credentials.assert_called_once_with("openai")
        settings = self.factory.call_args.kwargs["settings"]
        self.assertEqual((settings.chat_model, settings.timeout_seconds, settings.max_retries),
                         ("trf-model", 52, 2))
        messages = self.client.chat.call_args.args[0]
        self.client.chat.assert_called_once_with(messages, temperature=0, max_tokens=777)
        self.assertEqual([m["role"] for m in messages], ["system", "user", "user"])
        self.assertEqual(messages, read_jsonl(self.root / "prompts.jsonl")[0]["messages"])
        workspace = json.loads(messages[1]["content"].splitlines()[-1])
        self.assertEqual(workspace, {"sentence": SENTENCE, "TRF": prediction(FIRST)["spans"],
                                     "Helpfulness": prediction(SECOND)["spans"]})
        system, legend, task = (" ".join(m["content"].split()) for m in messages)
        self.assertIn("independent Skill extraction adjudicator", system)
        self.assertIn("self-annotation consensus or shared adjudication", system)
        self.assertIn("TRF expert uses relevant corpus-level terms (TRFs)", system)
        self.assertIn("Helpfulness expert evaluates the usefulness of retrieved examples", system)
        self.assertIn("agreement between them does not guarantee correctness", system)
        self.assertIn("without automatically favoring either expert", system)
        self.assertIn("object, domain, tool, or method", system)
        self.assertIn("An empty list means the expert identified no Skill.", legend)
        self.assertIn("A null value means the expert's prediction is unavailable.", legend)
        headings = [line for line in messages[2]["content"].splitlines() if line[:1].isdigit()]
        self.assertEqual(headings, [
            "1. Skill Validation", "2. Missing Skill Identification", "3. Span Boundary Refinement",
        ])
        self.assertIn("including Skills identified by both experts", task)
        self.assertIn("even when all available predictions are empty", task)
        self.assertIn("overlapping, split, or merged expressions", task)
        self.assertIn("boundaries that differ from those proposed by either expert", task)
        self.assertIn('{"annotated_sentence":"..."}', task)
        self.assertIn("Removing all tags must reproduce the original target sentence exactly", task)
        self.assertIn("Do not provide explanations", task)
        for forbidden in ("NEVER_SEND", "trf_inference", "multi_sample", "bidirectional",
                          "self_reflection", "sampling", "candidates", "sources", "4/5",
                          "skill-trf-historical", "trf-model"):
            self.assertNotIn(forbidden, str(messages))
        self.assertNotRegex(str(messages), r"\b[TH][IMRB]\b")
        self.assertEqual(read_jsonl(self.root / "predictions.jsonl")[0]["prediction"], prediction(LONG))
        self.assertEqual(load_json(self.root / "manifest.json")["usage_summary"]["cache_hit_rate"], .4)
        self.assertEqual({p.name for p in self.root.iterdir()},
                         {"input_snapshot.json", "manifest.json", "checkpoints.jsonl", "usage.jsonl",
                          "prompts.jsonl", "predictions.jsonl", "statuses.jsonl"})

    def test_qwen_overrides_and_bad_tag_do_not_trigger_second_stage(self):
        path = self.project / self.paths["trf"] / "manifest.json"
        atomic_write_json(path, {**load_json(path), "provider": {"resolved": "qwen"}})
        publish_results(path.parent)
        self.client.chat.return_value = response("Use <skill>SQL and SQL in data analysis .")
        self.run_agent("--temperature", "0.25", "--max-tokens", "123", "--model", "other")
        self.credentials.assert_called_once_with("qwen")
        self.assertEqual(self.factory.call_args.kwargs["settings"].chat_model, "other")
        self.assertEqual(self.client.chat.call_count, 1)
        self.assertEqual(self.client.chat.call_args.kwargs, {"temperature": .25, "max_tokens": 123})
        self.assertEqual(read_jsonl(self.root / "statuses.jsonl")[0]["status"], "format_error")

    def test_format_request_errors_resume_frozen_inputs_and_repair_outputs(self):
        self.baselines([prediction(FIRST)] * 3, [prediction(SECOND)] * 3)
        self.client.chat.side_effect = [response(), response("Sentence altered"),
                                       RuntimeError("bad " + SECRET), response(), response()]
        result = self.run_agent()
        self.assertTrue(result["has_errors"])
        rows = read_jsonl(self.root / "checkpoints.jsonl")
        self.assertEqual([x["status"] for x in rows], ["complete", "format_error", "request_error"])
        self.assertNotIn(SECRET, str(rows))
        self.assertEqual(rows[1]["attempts"][0]["content"], response("Sentence altered")["content"])
        self.assertIsNone(rows[1]["prediction"])
        original = read_jsonl(self.root / "prompts.jsonl")
        self.config.unlink()
        (self.project / self.paths["trf"] / "manifest.json").unlink()
        result = self.run_agent("--resume")
        self.assertFalse(result["has_errors"])
        self.assertEqual(self.client.chat.call_count, 5)
        self.assertEqual([call.args[0] for call in self.client.chat.call_args_list[3:]],
                         [p["messages"] for p in original[1:]])
        self.assertEqual(load_json(self.root / "manifest.json")["usage_summary"]["total_tokens"], 100)
        (self.root / "predictions.jsonl").unlink()
        self.credentials.reset_mock()
        self.run_agent("--resume")
        self.credentials.assert_not_called()
        self.assertEqual(len(read_jsonl(self.root / "predictions.jsonl")), 3)
        self.assertEqual(len(read_jsonl(self.root / "usage.jsonl")), 5)

    def test_interrupt_after_checkpoint_skips_committed_request(self):
        self.baselines([prediction()] * 2, [prediction()] * 2)
        self.client.chat.side_effect = [response(), KeyboardInterrupt(), response()]
        with self.assertRaises(KeyboardInterrupt):
            self.run_agent()
        self.run_agent("--resume")
        self.assertEqual(self.client.chat.call_count, 3)
        self.assertEqual(len(read_jsonl(self.root / "usage.jsonl")), 2)

    def test_preview_limit_overrides_and_isolation(self):
        self.baselines([prediction()] * 2, [prediction()] * 2)
        records = self.preview_records("--limit", "1", "--model", "other",
                                       "--temperature", "0.45", "--max-tokens", "888")
        self.assertEqual([r["idx"] for r in records], [1])
        self.assertFalse(self.root.exists())
        root = self.root.parent / ".previews/one"
        settings = load_json(root / "manifest.json")["settings"]
        self.assertEqual(settings["model"]["name"], "other")
        self.assertEqual(settings["generation"]["temperature"], 0.45)
        self.assertEqual(settings["generation"]["max_tokens"], 888)
        self.assertEqual(read_jsonl(root / "usage.jsonl"), [])
        self.credentials.assert_not_called()
        self.run_agent()
        self.assertEqual(self.client.chat.call_count, 2)
        with self.assertRaises(FileExistsError):
            self.run_agent()

    def test_resume_uses_saved_messages_without_rendering_templates(self):
        self.client.chat.side_effect = [RuntimeError("retry"), response()]
        self.assertTrue(self.run_agent()["has_errors"])
        path = self.root / "prompts.jsonl"
        prompts = read_jsonl(path)
        prompts[0]["messages"][-1]["content"] = "Saved adjudication task"
        atomic_write_jsonl(path, prompts)
        with patch.object(runner, "render_messages", side_effect=AssertionError("Unexpected render")):
            self.assertFalse(self.run_agent("--resume")["has_errors"])
            self.credentials.reset_mock()
            self.assertFalse(self.run_agent("--resume")["has_errors"])
        self.credentials.assert_not_called()
        self.assertEqual(self.client.chat.call_count, 2)
        self.assertEqual(self.client.chat.call_args.args[0], prompts[0]["messages"])
        self.assertEqual(read_jsonl(path), prompts)

    def test_resume_rejects_extra_manifest_and_snapshot_fields_after_rehashing(self):
        from common.io_utils import sha256_json
        from common.run_contract import checkpoint_identity

        self.client.chat.side_effect = [RuntimeError("retry"), response()]
        self.run_agent()
        path = self.root / "manifest.json"
        original = load_json(path)
        self.credentials.reset_mock()
        for layer, field in [
            ((), "prompts_sha256"), ((), "template_sha256"), ((), "future"), (("settings",), "parser_version"),
            (("settings",), "future"), (("sources", "trf"), "prompt_schema"), (("sources", "helpfulness"), "future"),
        ]:
            manifest = with_extra_field(original, layer, field, "b" * 64)
            atomic_write_json(path, manifest)
            with self.subTest(field=field, layer=layer), self.assertRaisesRegex(ValueError, field):
                self.run_agent("--resume")
            self.assertEqual(load_json(path), manifest)
        snapshot_path = self.root / "input_snapshot.json"
        snapshot = load_json(snapshot_path)
        self.assertEqual(set(snapshot), {"records"})
        for field in ("schema_version", "future"):
            damaged = {**snapshot, field: 1}
            manifest = {**original, "input_sha256": sha256_json(damaged)}
            manifest["config_sha256"] = checkpoint_identity(manifest)
            atomic_write_json(path, manifest)
            atomic_write_json(snapshot_path, damaged)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "fusion snapshot fields"):
                self.run_agent("--resume")
        self.credentials.assert_not_called()
        self.client.chat.assert_called_once()

    def test_resume_requires_messages_input_data_and_matching_configuration(self):
        self.run_agent()
        for flag, value in [("--model", "other"), ("--temperature", "0.1"),
                            ("--max-tokens", "888"), ("--limit", "2")]:
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "conflicts"):
                self.run_agent("--resume", flag, value)
        manifest_path = self.root / "manifest.json"
        original = load_json(manifest_path)
        for field in ("input_sha256", "parser_version", "schema_version", "settings"):
            data = deepcopy(original)
            data[field] = "modified"
            atomic_write_json(manifest_path, data)
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_agent("--resume")
        atomic_write_json(manifest_path, original)
        prompts = read_jsonl(self.root / "prompts.jsonl")
        atomic_write_jsonl(self.root / "prompts.jsonl", [{"idx": 1, "messages": []}])
        with self.assertRaisesRegex(ValueError, "Missing or invalid messages"):
            self.run_agent("--resume")
        atomic_write_jsonl(self.root / "prompts.jsonl", prompts)
        atomic_write_json(self.root / "input_snapshot.json", {"records": []})
        with self.assertRaisesRegex(ValueError, "inputs changed"):
            self.run_agent("--resume")

    def test_source_directories_must_be_unique_nonempty_fields(self):
        for branch in self.paths:
            other = {k: v for k, v in self.paths.items() if k != branch}
            invalid = ("", "   ", None, False, [], [self.paths[branch]], {"path": self.paths[branch]})
            for config in [other, *({**other, branch: value} for value in invalid)]:
                atomic_write_json(self.config, config)
                with self.subTest(config=config), self.assertRaisesRegex(ValueError, branch):
                    self.run_agent()
        self.config.write_text('{"trf":"a","trf":"b","helpfulness":"c"}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate source"):
            self.run_agent()
        self.assertFalse(self.root.exists())
        self.credentials.assert_not_called()

    def test_rejects_old_config_extra_keys_and_missing_directory(self):
        old = {branch + "_inference": path for branch, path in self.paths.items()}
        for config in (old, {**self.paths, "trf_sampling": ""}, {**self.paths, "typo": "extra"}):
            atomic_write_json(self.config, config)
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, "exactly two"):
                self.run_agent()
        atomic_write_json(self.config, {**self.paths, "trf": "missing"})
        with self.assertRaises(FileNotFoundError):
            self.run_agent()
        self.credentials.assert_not_called()

    def test_wrong_expert_ambiguous_metadata_and_unknown_mode_rejected(self):
        atomic_write_json(self.config, {"trf": self.paths["helpfulness"],
                                        "helpfulness": self.paths["trf"]})
        with self.assertRaisesRegex(ValueError, "Wrong branch"):
            self.run_agent()
        peer = self.enhanced("helpfulness", "multi_sample", [prediction(FIRST)])
        self.configure("trf", peer)
        with self.assertRaisesRegex(ValueError, "Wrong branch"):
            self.run_agent()
        trf = self.enhanced("trf", "multi_sample", [prediction(FIRST)])
        self.configure("trf", trf)
        saved = load_json(trf / "manifest.json")
        for update in ({"mode": "unknown"}, {"sources": {}}, {"sources": {"helpfulness": {}}},
                       {"branch": "helpfulness"}, {"mode": None}):
            atomic_write_json(trf / "manifest.json", {**saved, **update})
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.run_agent()
        self.assertFalse(self.root.exists())
        self.credentials.assert_not_called()

    def test_contradictory_prediction_and_status_rejected(self):
        path = self.project / self.paths["helpfulness"] / "statuses.jsonl"
        for rows in ([], [{"idx": 1, "status": "format_error"}],
                     [{"idx": 1, "status": "complete", "error": "broken"}],
                     [{"idx": 1, "status": "unknown"}], [{"idx": 1}], [{"idx": "1"}]):
            atomic_write_jsonl(path, rows)
            publish_results(path.parent)
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.run_agent()
        self.credentials.assert_not_called()

    def test_source_run_identity_checked_for_both_experts(self):
        for branch in ("trf", "helpfulness"):
            path = self.project / self.paths[branch] / "manifest.json"
            saved = load_json(path)
            for field in ("run_id", "parser_version", "prompt_version"):
                broken = load_json(path)
                if field == "run_id":
                    broken.pop(field)
                elif field == "parser_version":
                    broken[field] = "retired"
                else:
                    broken["settings"][field] = "retired"
                atomic_write_json(path, broken)
                with self.subTest(branch=branch, field=field), self.assertRaises(ValueError):
                    self.run_agent()
                self.assertFalse(self.root.exists())
                atomic_write_json(path, saved)
        self.credentials.assert_not_called()

    def test_new_run_ignores_missing_or_malformed_source_digests(self):
        for branch, directory in self.paths.items():
            path = self.project / directory / "manifest.json"
            manifest = load_json(path)
            if branch == "trf":
                manifest.pop("config_sha256")
                manifest.pop("results_sha256")
                manifest["settings"]["model"]["name"] = "current-model"
            else:
                manifest.update(config_sha256="stale", results_sha256=["invalid"])
            atomic_write_json(path, manifest)
        self.run_agent()
        self.assertEqual(self.factory.call_args.kwargs["settings"].chat_model, "current-model")
        record, = load_json(self.root / "input_snapshot.json")["records"]
        self.assertEqual(record["predictions"], {
            "trf": prediction(FIRST)["spans"], "helpfulness": prediction(SECOND)["spans"],
        })

    def test_freezes_current_predictions_and_statuses_despite_stale_source_digests(self):
        for mode in ("inference", "multi_sample", "self_reflection", "bidirectional"):
            with self.subTest(mode=mode):
                if mode == "inference":
                    root = group = self.project / self.paths["trf"]
                elif mode == "bidirectional":
                    root = self.interaction([prediction(FIRST)], [prediction(SECOND)])
                    group = root / "trf"
                else:
                    root = self.enhanced("trf", mode, [prediction(FIRST)])
                    group = root / (mode + "_all")
                self.configure("trf", root)
                status_root = root if mode == "bidirectional" else group
                manifest = load_json(root / "manifest.json")
                manifest["config_sha256"] = "0" * 64
                atomic_write_json(root / "manifest.json", manifest)
                atomic_write_jsonl(group / "predictions.jsonl", [
                    {"idx": 1, "sentence": SENTENCE, "prediction": None}])
                atomic_write_jsonl(status_root / "statuses.jsonl", [
                    {"idx": 1, "status": "request_error"}])
                if mode == "multi_sample":
                    with self.assertRaises(ValueError):
                        self.run_agent("--preview", run_id=mode)
                    continue
                result = self.run_agent("--preview", run_id=mode)
                record, = load_json(Path(result["preview_root"]) / "input_snapshot.json")["records"]
                self.assertIsNone(record["predictions"]["trf"])
                self.assertEqual(record["source_statuses"]["trf"], "request_error")
                self.assertEqual(record["predictions"]["helpfulness"], prediction(SECOND)["spans"])
                self.assertEqual(load_json(root / "manifest.json"), manifest)
        self.credentials.assert_not_called()

    def test_invalid_source_data_fails_before_any_call(self):
        file = self.project / self.paths["helpfulness"] / "predictions.jsonl"
        row, = read_jsonl(file)
        invalid = prediction(FIRST)
        invalid["spans"][0]["text"] = "not SQL"
        for rows in [[row, row], [{**row, "sentence": "X" + SENTENCE[1:]}],
                     [{**row, "prediction": invalid}], [{**row, "prediction": None}],
                     [{**row, "prediction": prediction(SHORT, LONG)}], [{**row, "idx": 7}]]:
            atomic_write_jsonl(file, rows)
            publish_results(file.parent)
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.run_agent()
        self.credentials.assert_not_called()

    def test_sentence_mismatch_is_checked_even_beyond_limit(self):
        self.baselines([prediction()] * 2, [prediction()] * 2)
        path = self.project / self.paths["helpfulness"] / "predictions.jsonl"
        first, second = read_jsonl(path)
        atomic_write_jsonl(path, [first, {**second, "sentence": SENTENCE + " "}])
        publish_results(path.parent)
        with self.assertRaisesRegex(ValueError, "sentences differ idx=2"):
            self.run_agent("--limit", "1")
        self.credentials.assert_not_called()

    def test_rejects_legacy_fields_inside_persisted_request_settings(self):
        for branch, root in self.paths.items():
            path = self.project / root / "manifest.json"
            saved = load_json(path)
            for block, key in (("model", "prompt_version"), ("generation", "prompt_version"),
                               ("model", "provider")):
                with self.subTest(branch=branch, block=block, key=key):
                    mixed = deepcopy(saved)
                    mixed["settings"][block][key] = "qwen" if key == "provider" else "old"
                    atomic_write_json(path, mixed)
                    with self.assertRaises(ValueError):
                        self.run_agent()
                    self.assertFalse(self.root.exists())
                    atomic_write_json(path, saved)
        self.credentials.assert_not_called()

    def test_resume_rejects_mixed_checkpoint_formats_before_repairs(self):
        self.run_agent()
        self.credentials.reset_mock()
        path = self.root / "checkpoints.jsonl"
        original, = read_jsonl(path)
        for change in ("checkpoint", "attempt", "content", "prediction", "reconstruction"):
            with self.subTest(change=change):
                row = deepcopy(original)
                attempt = row["attempts"][0]
                if change == "checkpoint":
                    row["prompt_version"] = "old"
                elif change == "attempt":
                    attempt["prompt_version"] = "old"
                elif change == "content":
                    attempt["content"] = json.dumps({"annotated_sentence": SENTENCE, "has_skill": 0})
                elif change == "prediction":
                    row["prediction"] = prediction(FIRST)
                else:
                    attempt["reconstruction"] = {}
                atomic_write_jsonl(path, [row])
                before = {p: p.read_bytes() for p in self.root.iterdir()}
                with self.assertRaisesRegex(ValueError, "idx=1"):
                    self.run_agent("--resume")
                self.assertEqual(before, {p: p.read_bytes() for p in self.root.iterdir()})
                # Also exercise the semantic checks independently of the checksum.
                from common.run_contract import bind_checkpoint
                row.pop("checkpoint_sha256")
                header = load_json(self.root / "manifest.json")
                atomic_write_jsonl(path, [bind_checkpoint(row, header["config_sha256"])])
                before = {p: p.read_bytes() for p in self.root.iterdir()}
                with self.assertRaisesRegex(ValueError, "idx=1"):
                    self.run_agent("--resume")
                self.assertEqual(before, {p: p.read_bytes() for p in self.root.iterdir()})
        self.credentials.assert_not_called()

    def test_obsolete_resume_rejected_before_any_request(self):
        self.run_agent()
        manifest = self.root / "manifest.json"
        for version in range(1, 7):
            atomic_write_json(manifest, {**load_json(manifest), "schema_version": version})
            with self.subTest(version=version), self.assertRaisesRegex(ValueError, "Incompatible fusion run"):
                self.run_agent("--resume")
        self.assertEqual(self.client.chat.call_count, 1)

    def test_powershell_launches_real_preview_in_temporary_project(self):
        shell = shutil.which("pwsh") or shutil.which("powershell")
        if not shell:
            self.skipTest("PowerShell is unavailable")
        for package in ("fusion_agent", "common", "bidirectional_interaction", "self_annotator"):
            shutil.copytree(CODE_ROOT / package, self.project / "code" / package,
                            ignore=shutil.ignore_patterns("__pycache__"))
        (self.project / "config").mkdir()
        shutil.copyfile(CODE_ROOT.parent / "config/consensus.json", self.project / "config/consensus.json")
        target = self.project / "scripts/fusion_agent"
        shutil.copytree(CODE_ROOT.parent / "scripts/fusion_agent", target)
        cmd = [shell, "-NoProfile", "-File", str(target / "run.ps1"), "-Preview",
               "-RunId", "one", "-SourcesConfig", "sources.json", "-Model", "test-model",
               "-Limit", "1", "-MaxTokens", "555", "-Temperature", "0.25",
               "-NoProgress", "-PythonExecutable", sys.executable]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        root = self.root.parent / ".previews/one"
        settings = load_json(root / "manifest.json")["settings"]
        self.assertEqual(settings["model"]["name"], "test-model")
        self.assertEqual(settings["generation"]["max_tokens"], 555)
        self.assertEqual(settings["generation"]["temperature"], 0.25)
        self.assertEqual(settings["limit"], 1)


if __name__ == "__main__":
    unittest.main()
