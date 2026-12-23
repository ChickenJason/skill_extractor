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
from demo_retrieval.runtime import resolve_retrieval  # noqa: E402
from helpfulness_inference.AskQwen_helpfulness import run_conversation  # noqa: E402
from helpfulness_inference.core import build_prompts, example_id_map  # noqa: E402


def parse_args(argv=None):
    return parse_inference_args(argv, __doc__, "helpfulness")


def _same_inputs(saved: Any, generated: Any) -> bool:
    """Allow harmless floating-point drift in retrieval metadata on resume."""
    if type(saved) is not type(generated):
        return False
    if isinstance(saved, dict):
        return (saved.keys() == generated.keys() and all(
            _same_inputs(saved[key], generated[key]) for key in saved
        ))
    if isinstance(saved, list):
        return len(saved) == len(generated) and all(
            _same_inputs(left, right) for left, right in zip(saved, generated)
        )
    if isinstance(saved, float):
        return math.isclose(saved, generated, rel_tol=0.0, abs_tol=1e-12)
    return saved == generated


def _same_retrieval_inputs(saved, generated):
    # The frozen validation limit is bound by the snapshot digest, not a retrieval input.
    inputs = [{k: v for k, v in row.items() if k != "max_reason_words"} for row in saved]
    return _same_inputs(inputs, generated)


def _prompt_records(inputs, args, progress=None, *, render=True):
    def prepare(query, evidence):
        prepared = (build_prompts(query, evidence) if render else
                    {"example_id_map": example_id_map(evidence)})
        return {**prepared, "retrieval": evidence, "retrieval_source": inputs["source"],
                "ranking_version": inputs["ranking_metadata"]["ranking_version"]}

    return prompt_records(inputs, args, progress, prepare)


def run(args, *, client_factory=None, progress=None):
    return run_inference(
        project_root=PROJECT_ROOT, args=args, branch="helpfulness",
        load_inputs=resolve_retrieval, generate=_prompt_records,
        same_inputs=_same_retrieval_inputs,
        run_conversation=run_conversation, require_credentials=require_credentials,
        create_client=partial(create_client, client_factory=client_factory),
        append_attempt=append_jsonl, progress=progress,
    )


def main(argv=None):
    return inference_main(argv, "Helpfulness", parse_args, run)


if __name__ == "__main__":
    raise SystemExit(main())
