from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.qwen_runtime import (  # noqa: E402
    apply_resolved_provider, create_client, require_credentials,
    require_resume_provider, resolve_provider,
)


def _model(**overrides):
    payload = {
        "name": "configured-model",
        "enable_thinking": False,
        "structured_output": True,
    }
    payload.update(overrides)
    return payload


def _generation():
    return {"timeout_seconds": 30, "max_retries": 2}


class _Factory:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class QwenRuntimeTests(unittest.TestCase):
    def test_require_credentials_defaults_to_dashscope(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "DASHSCOPE_API_KEY"):
                require_credentials()
            with self.assertRaisesRegex(ValueError, "DASHSCOPE_API_KEY"):
                require_credentials("qwen")
        with patch.dict(
            os.environ,
            {"DASHSCOPE_API_KEY": "dash-key", "DASHSCOPE_BASE_URL": "https://dashscope.example/v1"},
            clear=True,
        ):
            self.assertEqual(
                require_credentials(),
                ("dash-key", "https://dashscope.example/v1"),
            )

    def test_require_openai_credentials(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                require_credentials("openai")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=True):
            self.assertEqual(
                require_credentials("chatgpt"),
                ("sk-test", "https://api.openai.com/v1"),
            )
        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "sk-test", "OPENAI_BASE_URL": "https://openai.example/v1"},
            clear=True,
        ):
            self.assertEqual(
                require_credentials("openai"),
                ("sk-test", "https://openai.example/v1"),
            )

    def test_create_client_defaults_to_qwen_and_honors_provider(self) -> None:
        qwen_client = create_client(
            api_key="dash-key",
            base_url="https://dashscope.example/v1",
            model=_model(),
            generation=_generation(),
            client_factory=_Factory,
        )
        self.assertEqual(qwen_client.kwargs["settings"].provider, "qwen")
        self.assertFalse(qwen_client.kwargs["settings"].enable_thinking)

        openai_client = create_client(
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
            model=_model(provider="chatgpt"),
            generation=_generation(),
            client_factory=_Factory,
        )
        self.assertEqual(openai_client.kwargs["settings"].provider, "openai")
        self.assertEqual(openai_client.kwargs["settings"].chat_model, "configured-model")


    def test_resolve_provider_reads_model_and_config(self) -> None:
        self.assertEqual(resolve_provider(), "qwen")
        self.assertEqual(resolve_provider({"name": "m"}), "qwen")
        self.assertEqual(resolve_provider({"provider": "chatgpt"}), "openai")
        self.assertEqual(
            resolve_provider({"name": "m"}, {"provider": {"name": "aliyun-model-studio"}}),
            "qwen",
        )
        self.assertEqual(
            resolve_provider({"name": "m"}, {"provider": {"name": "openai"}}),
            "openai",
        )
        self.assertEqual(
            resolve_provider({"provider": "qwen"}, {"provider": {"name": "openai"}}),
            "qwen",
        )
        self.assertEqual(resolve_provider({}), "qwen")
        with self.assertRaisesRegex(ValueError, "Unknown provider"):
            resolve_provider({"provider": {"name": "openaii"}})
        self.assertEqual(resolve_provider({"provider": {"name": "openai"}}), "openai")
        self.assertEqual(
            resolve_provider({"provider": {"name": "test", "resolved": "openai"}}),
            "openai",
        )
        self.assertEqual(
            resolve_provider({
                "settings": {"model": {"name": "m"}},
                "provider": {"name": "test", "resolved": "openai"},
            }),
            "openai",
        )

    def test_require_credentials_and_create_client_share_provider(self) -> None:
        model = _model(provider="chatgpt")
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=True):
            api_key, base_url = require_credentials(model)
        self.assertEqual((api_key, base_url), ("sk-test", "https://api.openai.com/v1"))
        client = create_client(
            api_key=api_key,
            base_url=base_url,
            model=model,
            generation=_generation(),
            client_factory=_Factory,
        )
        self.assertEqual(client.kwargs["settings"].provider, "openai")
        self.assertEqual(resolve_provider(model), "openai")

    def test_apply_and_resume_resolved_provider(self) -> None:
        manifest = {
            "compatibility": {"model": {"name": "configured-model"}},
            "provider": {"name": "test", "base_url": None, "api_key": "<redacted>"},
        }
        compatibility = dict(manifest["compatibility"])
        self.assertEqual(
            apply_resolved_provider(
                manifest, {"name": "configured-model"}, {"provider": {"name": "chatgpt"}},
                name="test",
            ),
            "openai",
        )
        self.assertEqual(manifest["provider"]["name"], "test")
        self.assertEqual(manifest["provider"]["resolved"], "openai")
        self.assertEqual(manifest["compatibility"], compatibility)
        self.assertEqual(require_resume_provider(manifest, "openai"), "openai")
        with self.assertRaisesRegex(ValueError, "Cannot resume with chat provider"):
            require_resume_provider(manifest, "qwen")

        legacy = {"provider": {"name": "test", "base_url": None, "api_key": "<redacted>"}}
        with self.assertRaisesRegex(ValueError, "Cannot resume with chat provider"):
            require_resume_provider(legacy, "qwen")
        with self.assertRaisesRegex(ValueError, "Cannot resume with chat provider"):
            require_resume_provider(legacy, "openai")


if __name__ == "__main__":
    unittest.main()
