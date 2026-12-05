"""CLI for reproducible, resumable Helpfulness-assisted Skill span inference."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.inference_outputs import (  # noqa: E402
    GENERATED_FILE_NAMES,
    RESULT_FILE_NAMES,
    RESUME_COMPATIBILITY_FIELDS,
    clear_generated_files,
    latest_attempts,
    same_resume_settings,
    split_result_records as _split_result_records,
    write_result_artifacts,
    write_split_result_files as _write_split_result_files,
)
from common.io_utils import (  # noqa: E402
    append_jsonl,
    atomic_write_json,
    load_json,
    resolve_project_path,
    utc_now,
    validate_run_id,
)
from demo_retrieval.runtime import resolve_retrieval  # noqa: E402
from common.qwen_runtime import (  # noqa: E402
    apply_resolved_provider,
    require_resume_provider,
)
from helpfulness_inference.AskQwen_helpfulness import (  # noqa: E402
    STAGES,
    create_client,
    require_credentials,
    resolve_provider,
    run_conversation,
)
from helpfulness_inference.core import (  # noqa: E402
    PARSER_VERSION,
    PROMPT_VERSION,
    build_prompts,
)
from demo_retrieval.ranking import RANKING_RULES, RANKING_VERSION  # noqa: E402


_latest_attempts = latest_attempts
_clear_generated_files = clear_generated_files
_same_resume_settings = same_resume_settings
_RESULT_REQUIRED_FIELDS = {
    "idx", "sentence", "prediction", "prompts", "status", "error",
    "prompt_version", "retrieval", "responses", "parsed", "example_id_map",
    "retrieval_source", "ranking_version",
}
_PROCESS_EXTRA_FIELDS = (
    "example_id_map", "retrieval_source", "ranking_version",
)
ProgressCallback = Callable[[str], None]
DEFAULT_MAX_TOKENS = 4096


def _stderr_progress(message: str) -> None:
    print(f"[Helpfulness] {message}", file=sys.stderr, flush=True)


def _report(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", default="config/self_annotator_qwen.json")
    parser.add_argument(
        "--example-set", "--demo-input", dest="demo_input",
        help="Example sentence JSON; its embedding is matched by filename",
    )
    parser.add_argument(
        "--test-set", "--query-input", dest="query_input",
        help="Test sentence JSON; its embedding is matched by filename",
    )
    parser.add_argument(
        "--decisions", help="Override automatic latest completed matching self-annotation run"
    )
    parser.add_argument("--retrieval-input", help="Validated shared retrieval snapshot directory")
    parser.add_argument("--demo-embeddings", help="Override automatic example embedding match")
    parser.add_argument("--query-embeddings", help="Override automatic test embedding match")
    parser.add_argument("--neighbors", type=int)
    parser.add_argument("--examples", type=int)
    parser.add_argument("--ranking-rule", choices=RANKING_RULES)
    parser.add_argument(
        "--uncertainty-audit",
        help="Sample span-set audit; inferred beside --decisions for span_f1/span_jaccard",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model")
    parser.add_argument(
        "--max-tokens", type=int,
        help="Maximum output tokens per Qwen stage; defaults to at least 4096 for Helpfulness",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-progress", action="store_true", help="Suppress progress on stderr")
    args = parser.parse_args(argv)
    required = ["query_input"] if args.retrieval_input else ["demo_input", "query_input"]
    missing = [name.replace("_", "-") for name in required if not getattr(args, name)]
    if missing:
        parser.error(f"required input arguments are missing: {', '.join(missing)}")
    return args


def _compatibility(
    args: argparse.Namespace, paths: dict[str, Path], config_path: Path,
    model: dict[str, Any], generation: dict[str, Any], *,
    prompt_version: str = PROMPT_VERSION,
) -> dict[str, Any]:
    return {
        "parser_version": PARSER_VERSION,
        "prompt_version": prompt_version,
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
            "ranking_version": RANKING_VERSION,
            "ranking_rule": args.ranking_rule,
            "tie_break": "score_desc, similarity_desc, idx_asc",
            "source": str(paths.get("retrieval_input")) if "retrieval_input" in paths else "direct",
        },
        "limit": args.limit,
    }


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


def _prompt_records(
    inputs: dict[str, Any], args: argparse.Namespace, progress: ProgressCallback | None = None,
    *, prompt_version: str = PROMPT_VERSION,
) -> list[dict[str, Any]]:
    queries = inputs["queries"][:args.limit] if args.limit is not None else inputs["queries"]
    records = []
    total = len(queries)
    interval = max(1, total // 10)
    for position, query in enumerate(queries, start=1):
        evidence = inputs["by_idx"][query["idx"]]
        prepared = build_prompts(query, evidence, prompt_version=prompt_version)
        records.append({
            "idx": query["idx"],
            "sentence": query["sentence"],
            "prompt_version": prompt_version,
            "prompts": prepared["prompts"],
            "example_id_map": prepared["example_id_map"],
            "retrieval": evidence,
            "retrieval_source": inputs["source"],
            "ranking_version": RANKING_VERSION,
        })
        if position == 1 or position == total or position % interval == 0:
            _report(progress, f"Prompts/retrieval {position}/{total} idx={query['idx']}")
    return records


def split_result_records(
    records: list[dict[str, Any]], *,
    created_at_by_idx: dict[int, str | None] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Partition current query results into four idx-aligned JSONL datasets."""

    return _split_result_records(
        records, created_at_by_idx=created_at_by_idx,
        required_fields=_RESULT_REQUIRED_FIELDS, process_extra_fields=_PROCESS_EXTRA_FIELDS,
    )


def write_split_result_files(
    root: Path, records: list[dict[str, Any]], *,
    created_at_by_idx: dict[int, str | None] | None = None,
    refuse_mismatch: bool = False,
) -> None:
    _write_split_result_files(
        root, records, created_at_by_idx=created_at_by_idx, refuse_mismatch=refuse_mismatch,
        required_fields=_RESULT_REQUIRED_FIELDS, process_extra_fields=_PROCESS_EXTRA_FIELDS,
    )


def _write_outputs(
    root: Path, prompts: list[dict[str, Any]], attempts: list[dict[str, Any]],
    latest: dict[int, dict[str, Any]], *, write_legacy_results: bool = False,
) -> dict[str, Any]:
    results = []
    for prompt in prompts:
        attempt = latest.get(prompt["idx"])
        status = attempt["status"] if attempt else "pending"
        results.append({
            **prompt,
            "prompts": {
                **prompt["prompts"],
                "stage3": attempt.get("stage3_prompt") if attempt else None,
            },
            "status": status,
            "responses": attempt["responses"] if attempt else dict.fromkeys(STAGES),
            "parsed": attempt["parsed"] if attempt else dict.fromkeys(STAGES),
            "prediction": attempt["prediction"] if attempt else None,
            "error": attempt["error"] if attempt else None,
        })
    return write_result_artifacts(
        root, results, attempts, latest, write_legacy_results=write_legacy_results,
        required_fields=_RESULT_REQUIRED_FIELDS, process_extra_fields=_PROCESS_EXTRA_FIELDS,
    )


def run(
    args: argparse.Namespace, *, client_factory: Callable[..., Any] | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    validate_run_id(args.run_id)
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if args.max_tokens is not None and args.max_tokens < 1:
        raise ValueError("--max-tokens must be positive")
    config_path = resolve_project_path(PROJECT_ROOT, args.config).resolve()
    config = load_json(config_path)
    model = {
        "name": args.model or config["model"]["name"],
        "enable_thinking": False,
        "structured_output": True,
    }
    source_generation = config["generation"]
    generation = {
        "temperature": 0.0,
        "max_tokens": (
            args.max_tokens if args.max_tokens is not None
            else max(DEFAULT_MAX_TOKENS, int(source_generation["max_tokens"]))
        ),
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
    paths = retrieval_view["paths"]
    if "decisions" in paths:
        _report(progress, f"Using self-annotation decisions: {paths['decisions']}")
    _report(progress, "Loading and validating sentences, decisions, and vectors...")
    inputs = retrieval_view
    _report(
        progress,
        f"Inputs ready: queries={len(inputs['queries'])}, "
        f"eligible_examples={inputs['eligible_examples']}, "
        f"dimension={inputs['dimension']}",
    )
    root = PROJECT_ROOT / "output" / "helpfulness_inference" / args.run_id
    snapshot_path = root / "prompts" / "records.json"
    manifest_path = root / "manifest.json"
    prompt_version = PROMPT_VERSION
    if args.resume and manifest_path.is_file():
        saved = load_json(manifest_path)
        saved_settings = saved.get("compatibility") if isinstance(saved, dict) else None
        saved_version = (saved_settings.get("prompt_version")
                         if isinstance(saved_settings, dict) else None)
        if saved_version != PROMPT_VERSION:
            raise ValueError(
                f"Cannot resume Helpfulness run with prompt version {saved_version!r}; "
                f"current version is {PROMPT_VERSION!r}. Use a new run-id."
            )
    compatibility = _compatibility(
        args, paths, config_path, model, generation, prompt_version=prompt_version
    )
    generated = _prompt_records(inputs, args, progress, prompt_version=prompt_version)
    if args.resume:
        if not manifest_path.is_file() or not snapshot_path.is_file():
            raise FileNotFoundError(f"Cannot resume without manifest and prompt snapshot: {root}")
        manifest = load_json(manifest_path)
        if (manifest.get("run_id") != args.run_id
                or not _same_resume_settings(manifest.get("compatibility"), compatibility)):
            raise ValueError("Resume settings differ; omit --resume to rerun this run-id")
        require_resume_provider(manifest, client_model, config)
        prompts = load_json(snapshot_path)
        if not _same_prompt_snapshot(prompts, generated):
            raise ValueError("Resume prompts differ; omit --resume to rerun this run-id")
        manifest["resumed_at"] = utc_now()
    else:
        _clear_generated_files(root)
        prompts = generated
        atomic_write_json(snapshot_path, prompts)
        manifest = {
            "schema_version": 2,
            "run_id": args.run_id,
            "created_at": utc_now(),
            "status": "running",
            "compatibility": compatibility,
            "provider": {
                "name": config["provider"]["name"],
                "base_url": None,
                "api_key": "<redacted>",
            },
            "vector_dimension": inputs["dimension"],
            "eligible_examples": inputs["eligible_examples"],
        }
        apply_resolved_provider(
            manifest, client_model, config, name=config["provider"]["name"],
        )
    atomic_write_json(manifest_path, manifest)
    write_legacy_results = manifest.get("schema_version") == 1
    attempt_path = root / "attempts.jsonl"
    expected = {record["idx"] for record in prompts}
    latest, attempts = _latest_attempts(attempt_path, expected)
    pending = [
        prompt for prompt in prompts
        if latest.get(prompt["idx"], {}).get("status") != "complete"
    ]
    _report(
        progress,
        f"Online inference: total={len(prompts)}, "
        f"already_complete={len(prompts) - len(pending)}, pending={len(pending)}",
    )
    if not pending:
        summary = _write_outputs(
            root, prompts, attempts, latest, write_legacy_results=write_legacy_results
        )
        manifest["status"] = "completed"
        manifest["summary"] = summary
        atomic_write_json(manifest_path, manifest)
        _report(progress, f"All queries already complete; output={root}")
        return {"run_root": str(root), **summary}

    api_key, base_url = credentials if credentials is not None else require_credentials(client_model)
    client = create_client(
        api_key=api_key, base_url=base_url, model=client_model,
        generation=generation, client_factory=client_factory,
    )
    manifest["provider"]["base_url"] = base_url
    manifest["status"] = "running"
    atomic_write_json(manifest_path, manifest)
    for position, prompt in enumerate(pending, start=1):
        idx = prompt["idx"]
        attempt = run_conversation(
            client, prompt, generation, secrets=[api_key],
            on_stage=lambda stage, position=position, idx=idx: _report(
                progress,
                f"Online {position}/{len(pending)} idx={idx} Stage {stage[-1]}/3 requesting...",
            ),
        )
        append_jsonl(attempt_path, attempt)
        attempts.append(attempt)
        latest[prompt["idx"]] = attempt
        summary = _write_outputs(
            root, prompts, attempts, latest, write_legacy_results=write_legacy_results
        )
        manifest["summary"] = summary
        atomic_write_json(manifest_path, manifest)
        _report(
            progress,
            f"Online {position}/{len(pending)} idx={idx} status={attempt['status']}",
        )
    summary = _write_outputs(
        root, prompts, attempts, latest, write_legacy_results=write_legacy_results
    )
    manifest["status"] = (
        "completed" if summary["statuses"].get("complete") == len(prompts)
        else "completed_with_errors"
    )
    manifest["completed_at"] = utc_now()
    manifest["summary"] = summary
    atomic_write_json(manifest_path, manifest)
    _report(progress, f"Run finished: statuses={summary['statuses']}; output={root}")
    return {"run_root": str(root), **summary}


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        result = run(args, progress=None if args.no_progress else _stderr_progress)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        completed = result["statuses"].get("complete") == result["expected_queries"]
        return 0 if completed else 1
    except Exception as error:
        print(f"Helpfulness inference failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
