"""CLI for reproducible, resumable Helpfulness-assisted Skill span inference."""

from __future__ import annotations

from functools import partial
import math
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
from common.io_utils import append_jsonl  # noqa: E402
from common.qwen_runtime import create_client, require_credentials  # noqa: E402
from demo_retrieval.ranking import RANKING_VERSION  # noqa: E402
from demo_retrieval.runtime import resolve_retrieval  # noqa: E402
from helpfulness_inference.AskQwen_helpfulness import run_conversation  # noqa: E402
from helpfulness_inference.core import build_prompts, template_material  # noqa: E402


def parse_args(argv=None):
    return parse_inference_args(argv, __doc__, "helpfulness")


def _same_prompt_snapshot(saved: Any, generated: Any) -> bool:
    """Allow harmless floating-point drift in retrieval metadata on resume."""
    if type(saved) is not type(generated):
        return False
    if isinstance(saved, dict):
        return (saved.keys() == generated.keys() and all(
            _same_prompt_snapshot(saved[key], generated[key]) for key in saved
        ))
    if isinstance(saved, list):
        return len(saved) == len(generated) and all(
            _same_prompt_snapshot(left, right) for left, right in zip(saved, generated)
        )
    if isinstance(saved, float):
        return math.isclose(saved, generated, rel_tol=0.0, abs_tol=1e-12)
    return saved == generated


def _prompt_records(inputs, args, progress=None):
    def prepare(query, evidence):
        prepared = build_prompts(query, evidence)
        return {"prompts": prepared["prompts"], "example_id_map": prepared["example_id_map"],
                "retrieval": evidence, "retrieval_source": inputs["source"],
                "ranking_version": RANKING_VERSION}

    return prompt_records(inputs, args, progress, prepare)


def run(args, *, client_factory=None, progress=None):
    return run_inference(
        project_root=PROJECT_ROOT, args=args, branch="helpfulness",
        load_inputs=resolve_retrieval, generate=_prompt_records,
        templates=template_material, same_snapshot=_same_prompt_snapshot,
        run_conversation=run_conversation, require_credentials=require_credentials,
        create_client=partial(create_client, client_factory=client_factory),
        append_attempt=append_jsonl, progress=progress,
    )


def main(argv=None):
    return inference_main(argv, "Helpfulness", parse_args, run)


if __name__ == "__main__":
    raise SystemExit(main())
