from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import httpx
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.io_utils import sha256_json  # noqa: E402
from common.qwen_client import QwenClient, QwenSettings  # noqa: E402
from self_annotator import ask_qwen as ASK  # noqa: E402


EXPECTED_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "skill_inline_annotation_v1",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"annotated_sentence": {"type": "string"}},
            "required": ["annotated_sentence"],
            "additionalProperties": False,
        },
    },
}
QUERY = {
    "idx": 1,
    "sentence": "Synthetic test sentence.",
    "prompt": "Return the synthetic annotation as JSON.",
    "prompt_version": "synthetic-test-v1",
}


def config_fixture() -> dict:
    """A standalone fixture, independent of project configs, prompts, and datasets."""
    return {
        "schema_version": 1,
        "module": "self_annotator",
        "version": "synthetic-test-v1",
        "annotation_schema": "skill-inline-span-v1",
        "consensus_schema": "span-xmlc-majority-anchor-overlap-v2",
        "input": "unused.json",
        "prompt": {},
        "provider": {
            "name": "openai", "api_key": "test-key",
            "base_url": "https://example.invalid/v1",
        },
        "model": {"name": "test-model", "structured_output": True, "strict_schema": True},
        "generation": {
            "samples": 5, "max_tokens": 128, "max_retries": 4,
            "temperature": 0.7, "timeout_seconds": 30,
        },
        "aggregation": {
            "min_valid_samples": 3, "min_has_skill_votes": 3, "min_no_skill_votes": 4,
            "min_exact_candidate_votes": 3, "min_exact_accept_votes": 3,
            "min_family_candidate_votes": 3, "hard_match_family_votes": 3,
            "hard_match": {
                "overlap_metric": "anchor_character_coverage", "length_unit": "word_units",
                "threshold_base": 0.5, "threshold_step": 0.1, "threshold_cap": 0.9,
                "comparison_epsilon": 1e-8,
            },
        },
        "output": {"runs_root": "unused-runs"},
    }


def completion_response(*, refusal=None, content='{"annotated_sentence":"Synthetic."}'):
    return httpx.Response(200, json={
        "id": "synthetic-response", "object": "chat.completion", "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": content, "refusal": refusal,
        }}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7},
    })


def mock_sdk(respond) -> OpenAI:
    return OpenAI(
        api_key="test-key", base_url="https://example.invalid/v1", max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )


class GenericSchemaTests(unittest.TestCase):
    def test_common_client_accepts_an_unrelated_schema(self) -> None:
        schema = {
            "type": "object", "properties": {"answer": {"type": "integer"}},
            "required": ["answer"], "additionalProperties": False,
        }
        settings = QwenSettings(
            "test-model", "https://example.invalid/v1", provider="chatgpt",
            response_schema=schema, response_schema_name="generic_answer",
        )
        requests = []

        def respond(request):
            requests.append(json.loads(request.content))
            return completion_response(content='{"answer":42}')

        with mock_sdk(respond) as sdk:
            response = QwenClient(api_key="test-key", settings=settings, client=sdk).chat(
                [{"role": "user", "content": "Return JSON."}],
                temperature=0, max_tokens=128,
            )
        self.assertEqual(requests[0]["response_format"], {
            "type": "json_schema", "json_schema": {
                "name": "generic_answer", "strict": True, "schema": schema,
            },
        })
        self.assertEqual(response["response_format"], requests[0]["response_format"])

    def test_common_settings_reject_schema_conflicts(self) -> None:
        for provider in ("qwen", "dashscope", "aliyun-model-studio"):
            with self.subTest(provider=provider):
                with self.assertRaisesRegex(ValueError, "requires the openai provider"):
                    QwenSettings("test", "https://example.invalid", provider=provider,
                                 response_schema={"type": "object"})
        with self.assertRaisesRegex(ValueError, "requires structured_output=true"):
            QwenSettings("test", "https://example.invalid", provider="openai",
                         structured_output=False, response_schema={"type": "object"})

    def test_json_and_text_modes_record_actual_wire_format(self) -> None:
        for provider in ("qwen", "openai"):
            for structured in (True, False):
                with self.subTest(provider=provider, structured=structured):
                    requests = []

                    def respond(request):
                        requests.append(json.loads(request.content))
                        return completion_response()

                    with mock_sdk(respond) as sdk:
                        client = QwenClient(api_key="test-key", client=sdk, settings=QwenSettings(
                            "test-model", "https://example.invalid/v1",
                            provider=provider, structured_output=structured,
                        ))
                        response = client.chat([], temperature=0.7, max_tokens=128)
                    expected = {"type": "json_object"} if structured else None
                    self.assertEqual(response["response_format"], expected)
                    self.assertEqual(requests[0].get("response_format"), expected)
                    if not structured:
                        self.assertNotIn("response_format", requests[0])


class AnnotationSchemaTests(unittest.TestCase):
    def test_strict_config_validation_uses_resolved_provider(self) -> None:
        for provider in ("openai", "chatgpt", " OpenAI "):
            config = config_fixture()
            config["provider"]["name"] = provider
            ASK.validate_config(config)
        config = config_fixture()
        config["provider"]["name"] = "qwen"
        config["model"]["provider"] = "openai"
        ASK.validate_config(config)
        config["model"]["provider"] = "qwen"
        with self.assertRaisesRegex(ValueError, "requires the openai provider"):
            ASK.validate_config(config)

    def test_invalid_modes_fail_before_credentials_or_requests(self) -> None:
        invalid = [
            ({"strict_schema": "true"}, TypeError, "must be a boolean"),
            ({"strict_schema": 1}, TypeError, "must be a boolean"),
            ({"strict_schema": None}, TypeError, "must be a boolean"),
            ({"structured_output": False}, ValueError, "structured_output=true"),
            ({"provider": "qwen"}, ValueError, "requires the openai provider"),
        ]
        for change, error_type, message in invalid:
            with self.subTest(change=change), patch.dict(os.environ, {}, clear=True):
                config = config_fixture()
                config["model"].update(change)
                with self.assertRaisesRegex(error_type, message):
                    ASK.validate_config(config)
                with self.assertRaisesRegex(error_type, message):
                    ASK.build_client(config)
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "config.json"
                    path.write_text(json.dumps(config), encoding="utf-8")
                    with self.assertRaisesRegex(error_type, message):
                        ASK.load_runtime_config(path)

    def test_sdk_serializes_exact_strict_schema_and_raw_records_keep_it(self) -> None:
        requests = []

        def respond(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            requests.append(json.loads(request.content))
            return completion_response()

        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True,
        ):
            config_path = Path(directory) / "config.json"
            config_path.write_text(json.dumps(config_fixture()), encoding="utf-8")
            config = ASK.load_runtime_config(config_path)
            output = Path(directory) / "responses.jsonl"
            with mock_sdk(respond) as sdk:
                client = ASK.build_client(config, client=sdk)
                summary = ASK.generate_responses_batch(
                    client, [QUERY], config["generation"], output,
                    resume=False, fail_fast=True,
                )
            self.assertEqual(summary["statuses"], {"complete": 1})
            samples = json.loads(output.read_text(encoding="utf-8"))["samples"]
            self.assertEqual(len(samples), 5)
            self.assertTrue(all(sample["response_format"] == EXPECTED_FORMAT for sample in samples))
        self.assertEqual(len(requests), 5)
        for request in requests:
            self.assertEqual(request["response_format"], EXPECTED_FORMAT)
            self.assertEqual(request["max_completion_tokens"], 128)
            self.assertNotIn("max_tokens", request)
            self.assertNotIn("enable_thinking", request)

    def test_schema_rejection_is_nonretryable_and_never_falls_back_to_json_mode(self) -> None:
        requests = []

        def respond(request):
            requests.append(json.loads(request.content))
            return httpx.Response(400, json={"error": {
                "message": "This model does not support json_schema.",
                "type": "invalid_request_error", "param": "response_format",
                "code": "unsupported_value",
            }})

        config = config_fixture()
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True), mock_sdk(respond) as sdk:
            result = ASK.generate_response_per_query(
                ASK.build_client(config, client=sdk), QUERY, config["generation"],
            )
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["response_format"], EXPECTED_FORMAT)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["attempts"], 1)
        self.assertFalse(result["error"]["retriable"])
        self.assertEqual(result["response_format"], EXPECTED_FORMAT)

    def test_sdk_refusal_is_a_nonretryable_failure_even_with_content(self) -> None:
        for content in (None, '{"annotated_sentence":"Synthetic."}'):
            with self.subTest(content=content):
                requests = []

                def respond(request):
                    requests.append(json.loads(request.content))
                    return completion_response(refusal="Cannot comply. test-key", content=content)

                config = config_fixture()
                with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True), mock_sdk(respond) as sdk:
                    result = ASK.generate_response_per_query(
                        ASK.build_client(config, client=sdk), QUERY, config["generation"],
                    )
                self.assertEqual(len(requests), 1)
                self.assertEqual(result["status"], "failed")
                self.assertIsNone(result["content"])
                self.assertFalse(result["error"]["retriable"])
                self.assertIn("refused", result["error"]["message"])
                self.assertNotIn("test-key", result["error"]["message"])
                self.assertEqual(result["response_format"], EXPECTED_FORMAT)


class ManifestSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.input_path = self.root / "synthetic.json"
        self.input_path.write_text("[]", encoding="utf-8")
        self.config = config_fixture()
        self.config["output"]["runs_root"] = str(self.root / "runs")
        self.paths = ASK.build_run_paths(self.config, "schema-test")

    def compatibility(self, config=None):
        return ASK.compatibility_payload(
            input_path=self.input_path, records=[],
            config=self.config if config is None else config, limit=None,
        )

    def manifest(self, compatibility, *, resume=False):
        return ASK.create_or_validate_manifest(
            self.paths, run_id="schema-test", compatibility=compatibility,
            config=self.config, base_url="https://example.invalid/v1", resume=resume,
        )

    def test_strict_manifest_records_mode_identity_hash_and_resumes(self) -> None:
        compatibility = self.compatibility()
        self.assertEqual(compatibility["model"], {
            "name": "test-model", "enable_thinking": False, "structured_output": True,
            "strict_schema": True, "response_schema_name": "skill_inline_annotation_v1",
            "response_schema_sha256": sha256_json(EXPECTED_FORMAT["json_schema"]["schema"]),
        })
        manifest = self.manifest(compatibility)
        self.assertEqual(manifest["compatibility"], compatibility)
        resumed = self.manifest(self.compatibility(), resume=True)
        self.assertIn("resumed_at", resumed)

    def test_qwen_manifest_records_non_strict_mode_and_resumes(self) -> None:
        self.config["provider"]["name"] = "qwen"
        self.config["model"]["strict_schema"] = False
        compatibility = self.compatibility()
        self.assertEqual(compatibility["model"], {
            "name": "test-model", "enable_thinking": False, "structured_output": True,
            "strict_schema": False, "response_schema_name": None,
            "response_schema_sha256": None,
        })
        self.manifest(compatibility)
        resumed = self.manifest(self.compatibility(), resume=True)
        self.assertIn("resumed_at", resumed)

    def test_manifest_without_mode_metadata_cannot_resume_or_be_rewritten(self) -> None:
        self.config["provider"]["name"] = "qwen"
        self.config["model"]["strict_schema"] = False
        old_payload = self.compatibility()
        for field in ("strict_schema", "response_schema_name", "response_schema_sha256"):
            del old_payload["model"][field]
        self.manifest(old_payload)
        before = self.paths.manifest.read_bytes()
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.manifest(self.compatibility(), resume=True)
        self.assertEqual(self.paths.manifest.read_bytes(), before)

    def test_strict_run_cannot_resume_in_json_object_mode(self) -> None:
        self.manifest(self.compatibility())
        self.config["model"]["strict_schema"] = False
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.manifest(self.compatibility(), resume=True)

    def test_model_and_temperature_changes_block_resume(self) -> None:
        self.manifest(self.compatibility())
        for section, field, value in (
            ("model", "name", "different-model"),
            ("generation", "temperature", 0.4),
        ):
            with self.subTest(field=field):
                changed = deepcopy(self.config)
                changed[section][field] = value
                with self.assertRaisesRegex(ValueError, "does not match"):
                    self.manifest(self.compatibility(changed), resume=True)

    def test_schema_identity_or_definition_changes_block_resume(self) -> None:
        self.manifest(self.compatibility())
        changed_schema = deepcopy(ASK.ANNOTATION_RESPONSE_SCHEMA)
        changed_schema["properties"]["annotated_sentence"]["minLength"] = 1
        for name, value in (
            ("ANNOTATION_RESPONSE_SCHEMA_NAME", "skill_inline_annotation_v2"),
            ("ANNOTATION_RESPONSE_SCHEMA", changed_schema),
        ):
            with self.subTest(field=name), patch.object(ASK, name, value):
                with self.assertRaisesRegex(ValueError, "does not match"):
                    self.manifest(self.compatibility(), resume=True)


if __name__ == "__main__":
    unittest.main()
