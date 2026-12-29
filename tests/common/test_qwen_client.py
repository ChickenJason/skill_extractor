from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from self_annotator.config import load_config
from common.io_utils import MissingEnvironmentVariable, sha256_file  # noqa: E402
from common.qwen_client import QwenClient, QwenRequestError, QwenSettings  # noqa: E402


ASK_PATH = PROJECT_ROOT / "code" / "self_annotator" / "ask_qwen.py"
ASK_SPEC = importlib.util.spec_from_file_location("span_xmlc_ask_qwen", ASK_PATH)
assert ASK_SPEC and ASK_SPEC.loader
ASK = importlib.util.module_from_spec(ASK_SPEC)
sys.modules[ASK_SPEC.name] = ASK
ASK_SPEC.loader.exec_module(ASK)


class FakeCompletions:
    def __init__(self) -> None:
        self.calls = 0
        self.kwargs = None

    def create(self, **kwargs):
        self.calls += 1
        self.kwargs = kwargs
        return SimpleNamespace(
            id=f"response-{self.calls}",
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content='{"annotated_sentence":"No explicit skill."}'
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )


class FakeSDK:
    def __init__(self) -> None:
        self.completions = FakeCompletions()
        self.chat = SimpleNamespace(completions=self.completions)


def fake_client(fake: FakeSDK) -> QwenClient:
    return QwenClient(
        api_key="sk-test",
        settings=QwenSettings(
            chat_model="qwen-test",
            base_url="https://example.invalid/v1",
            max_retries=1,
        ),
        client=fake,
        sleep=lambda _: None,
    )


class QwenTests(unittest.TestCase):
    def test_five_samples_and_structured_json_are_preserved(self) -> None:
        fake = FakeSDK()
        query = {
            "idx": 1,
            "sentence": "No explicit skill.",
            "prompt": "annotate",
        }
        client = fake_client(fake)
        result = [ASK.generate_response_per_query(
            client, query, {"samples": 5, "temperature": 0.7, "max_tokens": 128}, sample_index=i,
        ) for i in range(5)]
        self.assertEqual([row["sample_index"] for row in result], list(range(5)))
        self.assertEqual(fake.completions.calls, 5)
        self.assertEqual(fake.completions.kwargs["response_format"], {"type": "json_object"})
        self.assertEqual(fake.completions.kwargs["extra_body"], {"enable_thinking": False})
        self.assertEqual(fake.completions.kwargs["model"], "qwen-test")
        self.assertEqual(fake.completions.kwargs["temperature"], 0.7)
        self.assertEqual(fake.completions.kwargs["max_tokens"], 128)

    def test_provider_specific_chat_requests(self) -> None:
        providers = {
            "qwen": "qwen",
            "aliyun-model-studio": "qwen",
            "dashscope": "qwen",
            " QWEN ": "qwen",
            "openai": "openai",
            "chatgpt": "openai",
            " ChatGPT ": "openai",
        }
        messages = [{"role": "user", "content": "Return a JSON object."}]
        for provider, expected in providers.items():
            for structured_output in (True, False):
                for model_override in (None, "override-model"):
                    with self.subTest(
                        provider=provider, structured_output=structured_output,
                        model_override=model_override,
                    ):
                        fake = FakeSDK()
                        settings = QwenSettings(
                            chat_model="configured-model",
                            base_url="https://example.invalid/v1",
                            enable_thinking=True,
                            structured_output=structured_output,
                            provider=provider,
                        )
                        client = QwenClient(api_key="sk-test", settings=settings, client=fake)
                        client.chat(
                            messages, temperature=0.4, max_tokens=256, model=model_override,
                        )
                        request = fake.completions.kwargs
                        self.assertEqual(settings.provider, expected)
                        self.assertEqual(request["model"], model_override or "configured-model")
                        self.assertEqual(request["messages"], messages)
                        self.assertEqual(request["temperature"], 0.4)
                        self.assertFalse(request["stream"])
                        self.assertNotIn("enable_thinking", request)
                        if expected == "qwen":
                            self.assertEqual(request["max_tokens"], 256)
                            self.assertNotIn("max_completion_tokens", request)
                            self.assertEqual(request["extra_body"], {"enable_thinking": True})
                        else:
                            self.assertEqual(request["max_completion_tokens"], 256)
                            self.assertNotIn("max_tokens", request)
                            self.assertNotIn("extra_body", request)
                        if structured_output:
                            self.assertEqual(request["response_format"], {"type": "json_object"})
                        else:
                            self.assertNotIn("response_format", request)

    def test_gpt6_sampling_mode_follows_actual_model_and_provider(self) -> None:
        for provider in ("openai", "chatgpt", "qwen"):
            for configured_model in ("gpt-6-luna", "gpt-6-sol", "gpt-4.1"):
                for override in (None, "gpt-6-luna", "gpt-6-sol", "gpt-4.1"):
                    with self.subTest(provider=provider, model=configured_model, override=override):
                        fake = FakeSDK()
                        client = QwenClient(
                            api_key="test-key",
                            settings=QwenSettings(
                                configured_model, "https://example.invalid/v1", provider=provider,
                            ),
                            client=fake,
                        )
                        client.chat(
                            [{"role": "user", "content": "Return JSON."}],
                            temperature=0.7, max_tokens=1024, model=override,
                        )
                        request = fake.completions.kwargs
                        self.assertEqual(request["temperature"], 0.7)
                        if provider != "qwen" and (override or configured_model) in {"gpt-6-luna", "gpt-6-sol"}:
                            self.assertEqual(request["reasoning_effort"], "none")
                        else:
                            self.assertNotIn("reasoning_effort", request)

    def test_luna_sdk_requests_resume_failed_samples_without_erasing_history(self) -> None:
        import httpx
        from openai import OpenAI

        requests = []

        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            # Reproduce the live 400 and the subsequent temperature restriction.
            unsupported = (
                "max_tokens" if "max_tokens" in body
                else "temperature" if body.get("reasoning_effort") != "none"
                else None
            )
            if unsupported:
                return httpx.Response(400, json={"error": {
                    "message": f"Unsupported parameter: {unsupported}",
                    "type": "invalid_request_error", "param": unsupported,
                    "code": "unsupported_parameter",
                }})
            return httpx.Response(200, json={
                "id": f"response-{len(requests)}", "object": "chat.completion",
                "created": 0, "model": "gpt-6-luna",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant",
                    "content": '{"annotated_sentence":"No explicit skill."}',
                }}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            })

        queries = [{
            "idx": idx, "sentence": "No explicit skill.",
            "prompt": "Return the annotation as JSON.",
        } for idx in (1, 2, 3)]
        config = load_config(PROJECT_ROOT / "config/self_annotator_qwen.json")
        config["provider"]["name"] = "openai"
        config["model"]["name"] = "gpt-6-luna"
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True,
        ):
            config_path = Path(directory) / "config.json"
            config_path.write_text(json.dumps({k: v for k, v in config.items()
                                            if k != "aggregation"}), encoding="utf-8")
            loaded = ASK.RuntimeConfig(load_config(config_path))
            settings = ASK.settings_payload(
                prompt_input_path=Path(directory)/"prompts.json", source_input_path=Path(directory)/"source.json",
                source_input_sha256="b" * 64, records=queries, config=config, limit=None,
            )
            manifest = {"run_id": "sdk-test", "settings": settings, "config_sha256": "a"*64,
                        "publication_status": "collecting"}
            journal = ASK.AttemptLog(Path(directory), manifest, queries)
            journal.begin()
            client = fake_client(FakeSDK())
            completed = []
            for i in range(5):
                sample = ASK.generate_response_per_query(client, queries[1], config["generation"], sample_index=i)
                completed.append(sample)
                journal.commit(2, sample)
            history = journal.path.read_bytes()
            manifest["checkpoint_progress"] = journal.progress()
            with OpenAI(
                api_key="test-key", base_url="https://example.invalid/v1", max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(respond)),
            ) as sdk:
                journal = ASK.AttemptLog(Path(directory), manifest, queries).replay()
                journal.begin()
                client = ASK.build_client(loaded, client=sdk)
                ASK._sample_pending(lambda: client, journal, loaded["generation"], True, ASK.Performance(1))
                latest = journal.records()
                summary = ASK.summarize_responses(latest, len(queries))
            self.assertEqual(summary["statuses"], {"complete": 3})
            self.assertEqual(summary["total_calls"], 15)
            self.assertTrue(journal.path.read_bytes().startswith(history))
            manifest["checkpoint_progress"] = journal.progress()
            latest = ASK.AttemptLog(Path(directory), manifest, queries).replay().records()
            self.assertEqual(latest[2]["samples"], completed)
            self.assertTrue(all(s["content"] for r in latest.values() for s in r["samples"]))
        self.assertEqual(len(requests), 10)
        for request in requests:
            self.assertEqual(request["model"], "gpt-6-luna")
            self.assertEqual(request["max_completion_tokens"], 1024)
            self.assertEqual(request["temperature"], 0.7)
            self.assertEqual(request["reasoning_effort"], "none")
            self.assertEqual(request["response_format"], {"type": "json_object"})
            self.assertNotIn("max_tokens", request)
            self.assertNotIn("enable_thinking", request)

    def test_settings_preserve_positional_arguments_and_default_provider(self) -> None:
        settings = QwenSettings("qwen-test", "https://example.invalid/v1", True, False, 30, 2, 0.5)
        self.assertEqual(settings.provider, "qwen")
        self.assertTrue(settings.enable_thinking)
        self.assertFalse(settings.structured_output)
        self.assertEqual(settings.timeout_seconds, 30)
        self.assertEqual(settings.max_retries, 2)
        self.assertEqual(settings.retry_initial_seconds, 0.5)

    def test_settings_reject_unknown_provider(self) -> None:
        for provider in ("unsupported", "", None):
            with self.subTest(provider=provider):
                with self.assertRaisesRegex(ValueError, "Unknown provider"):
                    QwenSettings("test-model", "https://example.invalid/v1", provider=provider)

    def test_missing_credentials_fail_before_any_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config = load_config(PROJECT_ROOT / "config/self_annotator_qwen.json")
            path.write_text(json.dumps({k: v for k, v in config.items()
                                            if k != "aggregation"}), encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(MissingEnvironmentVariable):
                    ASK.RuntimeConfig(load_config(path)).credentials

    def test_manifest_settings_contains_aggregation_and_digest(self) -> None:
        from common.io_utils import sha256_json

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "sentences.json"
            source.write_text("[]", encoding="utf-8")
            config = load_config(PROJECT_ROOT / "config/self_annotator_qwen.json")
            payload = ASK.settings_payload(
                prompt_input_path=Path(directory) / "prompts.json", source_input_path=source,
                records=[], config=config, limit=None,
            )
            self.assertTrue({"consensus_schema", "annotation_schema", "sampling_schema", "parser"}.isdisjoint(payload))
            self.assertEqual(payload["aggregation_sha256"], sha256_json({"aggregation": config["aggregation"]}))
            self.assertEqual(payload["aggregation"], config["aggregation"])
            self.assertEqual(payload["input_sha256"], sha256_file(source))
            self.assertNotIn("template_sha256", payload)
            self.assertNotIn("prompt_input_sha256", payload)

    def test_source_sentences_are_separate_from_prompt_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sentences.json"
            prompts = root / "prompts.json"
            source.write_text(
                json.dumps([{"idx": 1, "sentence": "source sentence"}]),
                encoding="utf-8",
            )
            prompt_records = [
                {
                    "idx": 1,
                    "sentence": "source sentence",
                    "prompt": "rendered prompt",
                }
            ]
            prompts.write_text(json.dumps(prompt_records), encoding="utf-8")
            config = load_config(PROJECT_ROOT / "config/self_annotator_qwen.json")
            ASK.validate_source_alignment(source, prompt_records, None)
            payload = ASK.settings_payload(
                prompt_input_path=prompts,
                source_input_path=source,
                records=prompt_records,
                config=config,
                limit=None,
            )
            self.assertEqual(payload["input_sha256"], sha256_file(source))
            self.assertEqual(payload["prompt_input_path"], str(prompts.resolve()))
            source.write_text(
                json.dumps([{"idx": 1, "sentence": "different"}]),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "align"):
                ASK.validate_source_alignment(source, prompt_records, None)

    def test_config_rejects_non_five_sampling_and_bad_iou_contract(self) -> None:
        config = load_config(PROJECT_ROOT / "config/self_annotator_qwen.json")
        config["provider"]["api_key"] = "test"
        config["provider"]["base_url"] = "https://example.invalid"
        ASK.validate_config(config)
        config["generation"]["samples"] = 4
        with self.assertRaisesRegex(ValueError, "exactly 5"):
            ASK.validate_config(config)
        config["generation"]["samples"] = 5
        config["aggregation"]["hard_match_family_votes"] = 5
        with self.assertRaisesRegex(ValueError, "Invalid aggregation fields"):
            ASK.validate_config(config)
        del config["aggregation"]["hard_match_family_votes"]
        for value in (0, True, -1, 1.01, float("inf"), float("nan"), "0.4", 0.5):
            config["aggregation"]["cluster_iou"] = value
            with self.assertRaises(ValueError):
                ASK.validate_config(config)

    def test_runtime_config_and_client_follow_resolved_provider(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config = load_config(PROJECT_ROOT / "config/self_annotator_qwen.json")
            config["provider"]["name"] = "chatgpt"
            path.write_text(json.dumps({k: v for k, v in config.items()
                                            if k != "aggregation"}), encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(MissingEnvironmentVariable) as ctx:
                    ASK.RuntimeConfig(load_config(path)).credentials
                self.assertIn("OPENAI_API_KEY", str(ctx.exception))
            with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=True):
                loaded = ASK.RuntimeConfig(load_config(path))
                client = ASK.build_client(loaded, client=FakeSDK())
            self.assertEqual(loaded["provider"]["api_key"], "sk-test")
            self.assertEqual(loaded["provider"]["base_url"], "https://api.openai.com/v1")
            self.assertEqual(client.settings.provider, "openai")
            self.assertEqual(client.settings.base_url, "https://api.openai.com/v1")

    def test_self_annotator_manifest_records_resolved_provider(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = load_config(PROJECT_ROOT / "config/self_annotator_qwen.json")
            config["provider"]["name"] = "openai"
            config["output"]["runs_root"] = str(Path(directory) / "runs")
            paths = ASK.build_run_paths(config, "annotator-test")
            settings = ASK.settings_payload(
                prompt_input_path=Path(directory)/"prompts.json", source_input_path=Path(directory)/"source.json",
                source_input_sha256="b" * 64, records=[], config=config, limit=None,
            )
            manifest = ASK.create_manifest(paths, settings=settings, config=config,
                                           base_url="https://api.openai.com/v1")
            self.assertEqual(manifest["provider"]["name"], "openai")
            self.assertEqual(manifest["provider"]["resolved"], "openai")
            self.assertNotIn("provider", manifest["settings"])
            config["provider"]["name"] = "aliyun-model-studio"
            with self.assertRaisesRegex(ValueError, "Cannot resume with chat provider"):
                ASK.load_resume_manifest(paths, settings, config)


    def test_t15_retry_boundary_rejects_internal_and_fatal_errors(self):
        from common.qwen_client import expected_request_error
        client = fake_client(FakeSDK())
        def fail(exc):
            def operation():
                raise exc
            return operation
        with self.assertRaises(AssertionError):
            client._retry(fail(AssertionError("internal")), "test")
        for code in (401, 403, 429, 503):
            error = RuntimeError("sk-test")
            error.status_code = code
            with self.assertRaises(QwenRequestError) as caught:
                client._retry(fail(error), "test")
            self.assertEqual(expected_request_error(caught.exception), code in (429, 503))
            self.assertNotIn("sk-test", str(caught.exception))

    def test_invalid_token_counts_are_request_errors(self):
        for count in (-1, True, 0.5, "1", "invalid"):
            fake = FakeSDK()
            fake.completions.create = lambda count=count, **kw: {
                "choices": [{"message": {"content": "ok"}}], "usage": {"total_tokens": count}}
            with self.assertRaisesRegex(QwenRequestError, "token usage") as ctx:
                fake_client(fake).chat([{"role": "user", "content": "test"}], temperature=0, max_tokens=16)
            self.assertEqual(ctx.exception.response_content, "ok")

    def test_refusal_preserves_redacted_content_or_reason(self):
        for content, expected in [(None, "refused <redacted>"), ("reply sk-test", "reply <redacted>")]:
            fake = FakeSDK()
            fake.completions.create = lambda **kw: {
                "choices": [{"message": {"content": content, "refusal": "refused sk-test"}}]}
            with self.assertRaisesRegex(QwenRequestError, "refused") as ctx:
                fake_client(fake).chat([{"role": "user", "content": "test"}], temperature=0, max_tokens=16)
            self.assertEqual(ctx.exception.response_content, expected)
            self.assertNotIn("sk-test", str(ctx.exception))

    def test_chat_records_cached_tokens_from_usage(self) -> None:
        messages = [{"role": "user", "content": "Return a JSON object."}]
        cases = [
            (SimpleNamespace(
                prompt_tokens=10, completion_tokens=5, total_tokens=15,
                prompt_tokens_details=SimpleNamespace(cached_tokens=7),
            ), 7),
            ({
                "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
                "prompt_tokens_details": {"cached_tokens": 4},
            }, 4),
            (SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15, cached_tokens=3), 3),
            ({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cached_tokens": 2}, 2),
            (SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15), 0),
            ({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}, 0),
            (None, 0),
            ({
                "prompt_tokens": 8, "completion_tokens": 1, "total_tokens": 9,
                "prompt_tokens_details": {"cached_tokens": 6}, "cached_tokens": 1,
            }, 6),
        ]
        for usage, cached in cases:
            with self.subTest(usage=usage):
                fake = FakeSDK()
                def create(usage=usage, **kwargs):
                    fake.completions.kwargs = kwargs
                    return SimpleNamespace(
                        id="response-1",
                        choices=[SimpleNamespace(
                            finish_reason="stop",
                            message=SimpleNamespace(content="ok"),
                        )],
                        usage=usage,
                    )
                fake.completions.create = create
                result = fake_client(fake).chat(messages, temperature=0, max_tokens=16)
                self.assertEqual(result["usage"]["cached_tokens"], cached)
                self.assertEqual(
                    set(result["usage"]),
                    {"prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens"},
                )


if __name__ == "__main__":
    unittest.main()
