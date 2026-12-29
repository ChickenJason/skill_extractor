"""CLI for reproducible, resumable Helpfulness-assisted Skill span inference."""

from __future__ import annotations

from functools import partial
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.inference_lifecycle import (  # noqa: E402
    inference_main, parse_inference_args, prompt_records, run_inference,
)
from common.io_utils import append_jsonl, approximately_equal
from common.qwen_runtime import create_client, require_credentials  # noqa: E402
from demo_retrieval.runtime import resolve_retrieval  # noqa: E402
from helpfulness_inference.AskQwen_helpfulness import run_conversation  # noqa: E402
from helpfulness_inference.core import MAX_REASON_WORDS, build_prompts, example_id_map  # noqa: E402


def parse_args(argv=None):
    return parse_inference_args(argv, __doc__, "helpfulness")


def _same_inputs(saved: Any, generated: Any) -> bool:
    """Allow harmless floating-point drift in retrieval metadata on resume."""
    return approximately_equal(saved, generated)


def _prompt_records(inputs, args, progress=None, *, render=True):
    def prepare(query, evidence):
        prepared = (build_prompts(query, evidence) if render else
                    {"example_id_map": example_id_map(evidence), "max_reason_words": MAX_REASON_WORDS})
        return {**prepared, "retrieval": evidence, "retrieval_source": inputs["source"]}

    return prompt_records(inputs, args, progress, prepare)


def run(args, *, client_factory=None, progress=None):
    return run_inference(
        project_root=PROJECT_ROOT, args=args, branch="helpfulness",
        load_inputs=resolve_retrieval, generate=_prompt_records,
        same_inputs=_same_inputs,
        run_conversation=run_conversation, require_credentials=require_credentials,
        create_client=partial(create_client, client_factory=client_factory),
        append_attempt=append_jsonl, progress=progress,
    )


def main(argv=None):
    return inference_main(argv, "Helpfulness", parse_args, run)


if __name__ == "__main__":
    raise SystemExit(main())
