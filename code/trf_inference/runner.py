"""CLI for reproducible, resumable TRF-assisted Skill span inference."""

from __future__ import annotations

import argparse
import json
import sys
from functools import partial
from operator import eq
from pathlib import Path
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.inference_lifecycle import execute_inference, prepare_inference  # noqa: E402
from common.inference_outputs import write_result_artifacts  # noqa: E402
from common.io_utils import append_jsonl, resolve_project_path, validate_run_id  # noqa: E402
from self_annotator.config import load_inference_config  # noqa: E402
from common.qwen_runtime import create_client, require_credentials, resolve_provider  # noqa: E402
from common.skill_spans import PARSER_VERSION  # noqa: E402
from demo_retrieval.cli import check_inputs  # noqa: E402
from demo_retrieval.runtime import resolve_retrieval  # noqa: E402
from trf_inference.AskQwen_trf import STAGES, run_conversation  # noqa: E402
from trf_inference.core import (  # noqa: E402
    template_material,
    attach_trfs,
    build_prompts,
    load_trf_inputs,
)
from demo_retrieval.ranking import RANKING_RULES, RANKING_VERSION  # noqa: E402


ProgressCallback = Callable[[str], None]


def _stderr_progress(message: str) -> None:
    print(f"[TRF] {message}", file=sys.stderr, flush=True)


def _report(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", default="config/self_annotator_qwen.json")
    parser.add_argument(
        "--example-set", dest="demo_input",
        help="Example sentence JSON; its embedding is matched by filename",
    )
    parser.add_argument(
        "--test-set", dest="query_input",
        help="Test sentence JSON; its embedding is matched by filename",
    )
    parser.add_argument("--decisions")
    parser.add_argument("--trf-input", required=True)
    parser.add_argument("--trf-embeddings", required=True)
    parser.add_argument("--retrieval-input", help="Validated shared retrieval snapshot directory")
    parser.add_argument("--demo-embeddings", help="Override automatic example embedding match")
    parser.add_argument("--query-embeddings", help="Override automatic test embedding match")
    parser.add_argument("--neighbors", type=int)
    parser.add_argument("--examples", type=int)
    parser.add_argument("--trf-top-k", type=int, default=5)
    parser.add_argument("--ranking-rule", choices=RANKING_RULES)
    parser.add_argument(
        "--uncertainty-audit",
        help="Sample span-set audit; inferred beside --decisions for span_f1/span_jaccard",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1,
                        help="Maximum simultaneous conversations (default: 1)")
    parser.add_argument("--model")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-progress", action="store_true", help="Suppress progress on stderr")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    check_inputs(parser, args, decisions_required=True)
    return args


def _compatibility(
    args: argparse.Namespace, paths: dict[str, Path], config_path: Path,
    model: dict[str, Any], generation: dict[str, Any],
) -> dict[str, Any]:
    return {
        "parser_version": PARSER_VERSION,
        "inputs": {
            name: {"path": str(path)}
            for name, path in paths.items()
        },
        "config_path": str(config_path),
        "model": model,
        "generation": generation,
        "retrieval": {
            "neighbors": args.neighbors,
            "examples": args.examples,
            "trf_top_k": args.trf_top_k,
            "ranking_version": RANKING_VERSION,
            "ranking_rule": args.ranking_rule,
            "tie_break": "score_desc, similarity_desc, idx_asc",
        },
        "limit": args.limit,
    }


def _prompt_records(
    inputs: dict[str, Any], args: argparse.Namespace, progress: ProgressCallback | None = None
) -> list[dict[str, Any]]:
    queries = inputs["queries"][:args.limit] if args.limit is not None else inputs["queries"]
    records = []
    total = len(queries)
    interval = max(1, total // 10)
    for position, query in enumerate(queries, start=1):
        evidence = attach_trfs(inputs["by_idx"][query["idx"]], inputs,
                               trf_top_k=args.trf_top_k)
        records.append({
            "idx": query["idx"],
            "sentence": query["sentence"],
            "prompts": build_prompts(query, evidence),
            "retrieval": evidence,
        })
        if position == 1 or position == total or position % interval == 0:
            _report(progress, f"Prompts/retrieval {position}/{total} idx={query['idx']}")
    return records


def _write_outputs(
    root: Path, prompts: list[dict[str, Any]], attempts: list[dict[str, Any]],
    latest: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    results = []
    for prompt in prompts:
        attempt = latest.get(prompt["idx"])
        status = attempt["status"] if attempt else "pending"
        results.append({
            **prompt,
            "status": status,
            "responses": attempt["responses"] if attempt else dict.fromkeys(STAGES),
            "parsed": attempt["parsed"] if attempt else dict.fromkeys(STAGES),
            "prediction": attempt["prediction"] if attempt else None,
            "error": attempt["error"] if attempt else None,
        })
    return write_result_artifacts(
        root, results, attempts, latest,
    )


def run(
    args: argparse.Namespace, *, client_factory: Callable[..., Any] | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    validate_run_id(args.run_id)
    root = PROJECT_ROOT / "output" / "trf_inference" / args.run_id
    if root.exists() and not args.resume:
        raise FileExistsError(f"Run ID already exists: {root}. Use --resume or a new run-id.")
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    if args.trf_top_k < 1:
        raise ValueError("--trf-top-k must be positive")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    config_path = resolve_project_path(PROJECT_ROOT, args.config).resolve()
    config = load_inference_config(config_path)
    model = {
        "name": args.model or config["model"]["name"],
        "enable_thinking": False,
        "structured_output": True,
    }
    source_generation = config["generation"]
    generation = {
        "temperature": 0.0,
        "max_tokens": int(source_generation["max_tokens"]),
        "timeout_seconds": float(source_generation["timeout_seconds"]),
        "max_retries": int(source_generation["max_retries"]),
    }
    if not isinstance(model["name"], str) or not model["name"].strip():
        raise ValueError("Model name must be non-empty")
    client_model = {**model, "provider": resolve_provider(model, config)}
    credentials = require_credentials(client_model) if not args.resume else None
    retrieval_view = resolve_retrieval(PROJECT_ROOT, args)
    for field in ("neighbors", "examples", "ranking_rule"):
        setattr(args, field, retrieval_view["parameters"][field])
    paths = {
        **retrieval_view["paths"],
        "trf_input": resolve_project_path(PROJECT_ROOT, args.trf_input).resolve(),
        "trf_embeddings": resolve_project_path(PROJECT_ROOT, args.trf_embeddings).resolve(),
    }
    _report(progress, "Loading and validating sentences, decisions, and vectors...")
    inputs = {**retrieval_view, **load_trf_inputs(paths, retrieval_view["dimension"])}
    _report(
        progress,
        f"Inputs ready: queries={len(inputs['queries'])}, "
        f"eligible_examples={inputs['eligible_examples']}, TRFs={len(inputs['trf_words'])}, "
        f"dimension={inputs['dimension']}",
    )
    prompts, manifest = prepare_inference(
        root, "trf", _prompt_records(inputs, args, progress), template_material(),
        _compatibility(args, paths, config_path, model, generation), inputs, client_model, config,
        resume=args.resume, same_snapshot=eq,
    )
    return execute_inference(
        root, prompts, manifest, workers=args.workers,
        credentials=lambda: credentials if credentials is not None else require_credentials(client_model),
        create_client=partial(create_client, model=client_model, generation=generation,
                              client_factory=client_factory),
        run_conversation=run_conversation, write_outputs=_write_outputs,
        append_attempt=append_jsonl, progress=progress,
    )


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        result = run(args, progress=None if args.no_progress else _stderr_progress)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        completed = result["statuses"].get("complete") == result["expected_queries"]
        return 0 if completed else 1
    except Exception as error:
        print(f"TRF inference failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
