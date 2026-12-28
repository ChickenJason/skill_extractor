"""CLI for reproducible, resumable TRF-assisted Skill span inference."""

from __future__ import annotations

from functools import partial
from operator import eq
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.consensus.config import consensus_scope  # noqa: E402
from common.inference_lifecycle import (  # noqa: E402
    inference_main, parse_inference_args, prompt_records, run_inference,
)
from common.io_utils import append_jsonl, resolve_project_path  # noqa: E402
from common.qwen_runtime import create_client, require_credentials  # noqa: E402
from demo_retrieval.runtime import resolve_retrieval  # noqa: E402
from trf_inference.AskQwen_trf import run_conversation  # noqa: E402
from trf_inference.core import attach_trfs, build_prompts, load_trf_inputs  # noqa: E402


def parse_args(argv=None):
    return parse_inference_args(argv, __doc__, "trf")


@consensus_scope()
def load_inputs(project_root, args):
    inputs = resolve_retrieval(project_root, args)
    inputs["paths"].update({
        name: resolve_project_path(project_root, getattr(args, name)).resolve()
        for name in ("trf_input", "trf_embeddings")
    })
    inputs.update(load_trf_inputs(inputs["paths"], inputs["dimension"]))
    inputs["upstream"]["trf"] = inputs["trf_origin"]
    return inputs


def _prompt_records(inputs, args, progress=None, *, render=True):
    top_k = 5 if args.trf_top_k is None else args.trf_top_k

    def prepare(query, evidence):
        retrieval = attach_trfs(evidence, inputs, trf_top_k=top_k)
        record = {"retrieval": retrieval}
        if render:
            record["prompts"] = build_prompts(query, retrieval)
        return record

    return prompt_records(inputs, args, progress, prepare)


def run(args, *, client_factory=None, progress=None):
    return run_inference(
        project_root=PROJECT_ROOT, args=args, branch="trf",
        load_inputs=load_inputs, generate=_prompt_records,
        same_inputs=eq,
        run_conversation=run_conversation, require_credentials=require_credentials,
        create_client=partial(create_client, client_factory=client_factory),
        append_attempt=append_jsonl, progress=progress,
    )


def main(argv=None):
    return inference_main(argv, "TRF", parse_args, run)


if __name__ == "__main__":
    raise SystemExit(main())
