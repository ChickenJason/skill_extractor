from __future__ import annotations

import unittest
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[2] / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.reflection_render import empty_usage, render_reflection_messages
from common.reflection_state import validate_reflection_metadata


class ReflectionMetadataTests(unittest.TestCase):
    def test_resume_does_not_scan_usage_history(self) -> None:
        class History(list):
            def __iter__(self):
                raise AssertionError("Replayed historical usage")

            def __getitem__(self, key):
                raise AssertionError("Read a historical usage entry")

        validate_reflection_metadata({
            "provider": {"resolved": "qwen"},
            "usage_all_attempts": empty_usage(),
            "usage_requests": History([{}]),
        })


class RenderReflectionMessagesTests(unittest.TestCase):
    def test_role_split_keeps_three_parts_in_order(self) -> None:
        messages = render_reflection_messages("PREFIX", "WORKSPACE", "TASK")
        self.assertEqual(messages, [
            {"role": "system", "content": "PREFIX"},
            {"role": "user", "content": "WORKSPACE"},
            {"role": "user", "content": "TASK"},
        ])

    def test_empty_workspace_still_keeps_the_layout(self) -> None:
        messages = render_reflection_messages("PREFIX", "", "TASK")
        self.assertEqual([item["role"] for item in messages], ["system", "user", "user"])
        self.assertEqual(messages[0]["content"], "PREFIX")
        self.assertEqual(messages[1]["content"], "")
        self.assertEqual(messages[2]["content"], "TASK")


if __name__ == "__main__":
    unittest.main()
