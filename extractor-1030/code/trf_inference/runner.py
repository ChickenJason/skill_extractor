"""CLI for reproducible, resumable TRF-assisted Skill span inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.io_utils import (  # noqa: E402
    append_jsonl,
    atomic_write_json,
    atomic_write_jsonl,
    load_json,
    read_jsonl,
    resolve_project_path,
    sha256_file,
    sha256_json,
    utc_now,
    validate_run_id,
)
from trf_inference.AskQwen_trf import (  # noqa: E402
    STAGES,
    create_client,
    require_credentials,
    run_conversation,
)
from trf_inference.core import (  # noqa: E402
    PARSER_VERSION,
    PROMPT_VERSION,
    build_prompts,
    load_inputs,
    retrieve,
)
from trf_inference.ranking import RANKING_RULES, RANKING_VERSION  # noqa: E402


RESULT_FILE_NAMES = (
    "predictions.jsonl", "prompts.jsonl", "statuses.jsonl", "process.jsonl"
)
ProgressCallback = Callable[[str], None]


def _stderr_progress(message: str) -> None:
    print(f"[TRF] {message}", file=sys.stderr, flush=True)


def _report(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", default="config/self_annotator.json")
    parser.add_argument(
        "--example-set", "--demo-input", dest="demo_input", required=True,
        help="Example sentence JSON; its embedding is matched by filename",
    )
    parser.add_argument(
        "--test-set", "--query-input", dest="query_input", required=True,
        help="Test sentence JSON; its embedding is matched by filename",
    )
    parser.add_argument("--decisions", required=True)
    parser.add_argument("--trf-input", required=True)
    parser.add_argument("--trf-embeddings", required=True)
    parser.add_argument("--demo-embeddings", help="Override automatic example embedding match")
    parser.add_argument("--query-embeddings", help="Override automatic test embedding match")
    parser.add_argument("--neighbors", type=int, default=50)
    parser.add_argument("--examples", type=int, default=16)
    parser.add_argument("--trf-top-k", type=int, default=5)
    parser.add_argument("--ranking-rule", choices=RANKING_RULES, default="exact_votes")
    parser.add_argument(
        "--uncertainty-audit",
        help="Sample span-set audit; inferred beside --decisions for span_f1/span_jaccard",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-progress", action="store_true", help="Suppress progress on stderr")
    return parser.parse_args(argv)


def _auto_embedding_path(input_path: Path, *, kind: str, override_flag: str) -> Path:
    path = (PROJECT_ROOT / "output" / "context_embeddings" / f"{input_path.stem}.pkl").resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"No matching {kind} embedding for {input_path.name}: {path}. "
            f"Generate it or pass {override_flag}."
        )
    return path


def _paths(args: argparse.Namespace) -> dict[str, Path]:
    if args.uncertainty_audit and args.ranking_rule == "exact_votes":
        raise ValueError("--uncertainty-audit requires --ranking-rule span_f1 or span_jaccard")
    demo_input = resolve_project_path(PROJECT_ROOT, args.demo_input).resolve()
    query_input = resolve_project_path(PROJECT_ROOT, args.query_input).resolve()
    for kind, path in (("example set", demo_input), ("test set", query_input)):
        if not path.is_file():
            raise FileNotFoundError(f"{kind} file does not exist: {path}")
    demo_embeddings = (
        resolve_project_path(PROJECT_ROOT, args.demo_embeddings).resolve()
        if args.demo_embeddings else _auto_embedding_path(
            demo_input, kind="example", override_flag="--demo-embeddings"
        )
    )
    query_embeddings = (
        resolve_project_path(PROJECT_ROOT, args.query_embeddings).resolve()
        if args.query_embeddings else _auto_embedding_path(
            query_input, kind="test", override_flag="--query-embeddings"
        )
    )
    decisions_path = resolve_project_path(PROJECT_ROOT, args.decisions).resolve()
    paths = {
        "demo_input": demo_input,
        "decisions": decisions_path,
        "demo_embeddings": demo_embeddings,
        "query_input": query_input,
        "query_embeddings": query_embeddings,
        "trf_input": resolve_project_path(PROJECT_ROOT, args.trf_input).resolve(),
        "trf_embeddings": resolve_project_path(PROJECT_ROOT, args.trf_embeddings).resolve(),
    }
    if args.ranking_rule in {"span_f1", "span_jaccard"}:
        audit = (
            resolve_project_path(PROJECT_ROOT, args.uncertainty_audit).resolve()
            if args.uncertainty_audit
            else decisions_path.parent.parent / "aggregated" / "uncertainty_audit.jsonl"
        )
        if not audit.is_file():
            raise FileNotFoundError(
                f"Ranking rule {args.ranking_rule} requires uncertainty audit: {audit}. "
                "Pass --uncertainty-audit to override."
            )
        paths["uncertainty_audit"] = audit
    return paths


def _compatibility(
    args: argparse.Namespace, paths: dict[str, Path], config_path: Path,
    model: dict[str, Any], generation: dict[str, Any],
) -> dict[str, Any]:
    return {
        "parser_version": PARSER_VERSION,
        "prompt_version": PROMPT_VERSION,
        "inputs": {
            name: {"path": str(path), "sha256": sha256_file(path)}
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
        evidence = retrieve(
            query, inputs, neighbors=args.neighbors, examples=args.examples,
            trf_top_k=args.trf_top_k,
        )
        records.append({
            "idx": query["idx"],
            "sentence": query["sentence"],
            "prompt_version": PROMPT_VERSION,
            "prompts": build_prompts(query, evidence),
            "retrieval": evidence,
        })
        if position == 1 or position == total or position % interval == 0:
            _report(progress, f"Prompts/retrieval {position}/{total} idx={query['idx']}")
    return records


def _latest_attempts(
    attempt_path: Path, expected: set[int]
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    attempts = read_jsonl(attempt_path)
    latest: dict[int, dict[str, Any]] = {}
    for attempt in attempts:
        idx = attempt.get("idx")
        if type(idx) is not int or idx not in expected:
            raise ValueError(f"Attempt record has unexpected idx: {idx!r}")
        latest[idx] = attempt
    return latest, attempts


def split_result_records(
    records: list[dict[str, Any]], *,
    created_at_by_idx: dict[int, str | None] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Partition current query results into four idx-aligned JSONL datasets."""

    split: dict[str, list[dict[str, Any]]] = {
        name: [] for name in RESULT_FILE_NAMES
    }
    seen: set[int] = set()
    required = {
        "idx", "sentence", "prediction", "prompts", "status", "error",
        "prompt_version", "retrieval", "responses", "parsed",
    }
    for record in records:
        if not isinstance(record, dict):
            raise TypeError("Result record must be an object")
        missing = required - set(record)
        if missing:
            raise ValueError(f"Result record is missing fields: {sorted(missing)}")
        idx = record["idx"]
        if type(idx) is not int:
            raise ValueError(f"Result record has invalid idx: {idx!r}")
        if idx in seen:
            raise ValueError(f"Result records contain duplicate idx: {idx}")
        seen.add(idx)
    for record in sorted(records, key=lambda item: item["idx"]):
        idx = record["idx"]
        created_at = record.get("created_at")
        if created_at_by_idx is not None and idx in created_at_by_idx:
            created_at = created_at_by_idx[idx]
        split["predictions.jsonl"].append({
            "idx": idx, "sentence": record["sentence"],
            "prediction": record["prediction"],
        })
        split["prompts.jsonl"].append({
            "idx": idx, "prompts": record["prompts"],
        })
        split["statuses.jsonl"].append({
            "idx": idx, "status": record["status"], "error": record["error"],
        })
        split["process.jsonl"].append({
            "idx": idx, "prompt_version": record["prompt_version"],
            "retrieval": record["retrieval"], "responses": record["responses"],
            "parsed": record["parsed"], "created_at": created_at,
        })
    return split


def write_split_result_files(
    root: Path, records: list[dict[str, Any]], *,
    created_at_by_idx: dict[int, str | None] | None = None,
    refuse_mismatch: bool = False,
) -> None:
    split = split_result_records(records, created_at_by_idx=created_at_by_idx)
    if refuse_mismatch:
        for name, rows in split.items():
            path = root / name
            if path.exists() and read_jsonl(path) != rows:
                raise FileExistsError(f"Existing split output differs: {path}")
    for name, rows in split.items():
        path = root / name
        if not refuse_mismatch or not path.exists():
            atomic_write_jsonl(path, rows)


def _write_outputs(
    root: Path, prompts: list[dict[str, Any]], attempts: list[dict[str, Any]],
    latest: dict[int, dict[str, Any]], *, write_legacy_results: bool = False,
) -> dict[str, Any]:
    results = []
    statuses: dict[str, int] = {}
    for prompt in prompts:
        attempt = latest.get(prompt["idx"])
        status = attempt["status"] if attempt else "dry_run"
        statuses[status] = statuses.get(status, 0) + 1
        results.append({
            **prompt,
            "status": status,
            "responses": attempt["responses"] if attempt else dict.fromkeys(STAGES),
            "parsed": attempt["parsed"] if attempt else dict.fromkeys(STAGES),
            "prediction": attempt["prediction"] if attempt else None,
            "error": attempt["error"] if attempt else None,
        })
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    successful_calls = 0
    for attempt in attempts:
        for response in attempt.get("responses", {}).values():
            if response is None:
                continue
            successful_calls += 1
            for field in usage:
                usage[field] += int(response.get("usage", {}).get(field, 0) or 0)
    summary = {
        "updated_at": utc_now(),
        "expected_queries": len(prompts),
        "statuses": statuses,
        "attempt_records": len(attempts),
        "successful_stage_calls": successful_calls,
        "usage_all_attempts": usage,
    }
    write_split_result_files(
        root, results,
        created_at_by_idx={idx: attempt.get("created_at")
                           for idx, attempt in latest.items()},
    )
    if write_legacy_results:
        atomic_write_jsonl(root / "results.jsonl", results)
    atomic_write_json(root / "summary.json", summary)
    return summary


def run(
    args: argparse.Namespace, *, client_factory: Callable[..., Any] | None = None,
    progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    validate_run_id(args.run_id)
    for field in ("neighbors", "examples", "trf_top_k"):
        if getattr(args, field) < 1:
            raise ValueError(f"--{field.replace('_', '-')} must be positive")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    credentials = require_credentials() if not args.dry_run and not args.resume else None
    paths = _paths(args)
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
        "max_tokens": int(source_generation["max_tokens"]),
        "timeout_seconds": float(source_generation["timeout_seconds"]),
        "max_retries": int(source_generation["max_retries"]),
    }
    if not isinstance(model["name"], str) or not model["name"].strip():
        raise ValueError("Model name must be non-empty")
    _report(progress, "Loading and validating sentences, decisions, and vectors...")
    inputs = load_inputs(paths, ranking_rule=args.ranking_rule)
    _report(
        progress,
        f"Inputs ready: queries={len(inputs['queries'])}, "
        f"eligible_examples={len(inputs['demos'])}, TRFs={len(inputs['trf_words'])}, "
        f"dimension={inputs['dimension']}",
    )
    compatibility = _compatibility(args, paths, config_path, model, generation)
    generated = _prompt_records(inputs, args, progress)
    prompt_hash = sha256_json(generated)
    root = PROJECT_ROOT / "output" / "trf_inference" / args.run_id
    snapshot_path = root / "prompts" / "records.json"
    manifest_path = root / "manifest.json"
    if args.resume:
        if not manifest_path.is_file() or not snapshot_path.is_file():
            raise FileNotFoundError(f"Cannot resume without manifest and prompt snapshot: {root}")
        manifest = load_json(manifest_path)
        if manifest.get("compatibility") != compatibility:
            raise ValueError("Resume inputs or configuration differ from the existing run")
        prompts = load_json(snapshot_path)
        snapshot_hash = sha256_json(prompts)
        if manifest.get("prompt_sha256") != snapshot_hash or snapshot_hash != prompt_hash:
            raise ValueError("Resume prompt snapshot differs from regenerated prompts")
        manifest["resumed_at"] = utc_now()
    else:
        if root.exists():
            raise FileExistsError(
                f"Run directory already exists: {root}; use --resume or a new run-id"
            )
        root.mkdir(parents=True)
        prompts = generated
        atomic_write_json(snapshot_path, prompts)
        manifest = {
            "schema_version": 2,
            "run_id": args.run_id,
            "created_at": utc_now(),
            "status": "running",
            "compatibility": compatibility,
            "prompt_sha256": prompt_hash,
            "provider": {
                "name": config["provider"]["name"],
                "base_url": None,
                "api_key": "<redacted>",
            },
            "vector_dimension": inputs["dimension"],
            "eligible_examples": len(inputs["demos"]),
        }
    atomic_write_json(manifest_path, manifest)
    write_legacy_results = manifest.get("schema_version") == 1
    attempt_path = root / "attempts.jsonl"
    expected = {record["idx"] for record in prompts}
    latest, attempts = _latest_attempts(attempt_path, expected)
    if args.dry_run:
        summary = _write_outputs(
            root, prompts, attempts, latest, write_legacy_results=write_legacy_results
        )
        manifest["status"] = "dry_run" if not attempts else (
            "completed" if summary["statuses"].get("complete") == len(prompts)
            else "completed_with_errors"
        )
        manifest["summary"] = summary
        atomic_write_json(manifest_path, manifest)
        count = len(prompts)
        noun = "query" if count == 1 else "queries"
        _report(progress, f"Dry-run complete: {count} {noun}, 0 model calls; output={root}")
        return {"run_root": str(root), **summary}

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

    api_key, base_url = credentials if credentials is not None else require_credentials()
    client = create_client(
        api_key=api_key, base_url=base_url, model=model,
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
        return 0 if args.dry_run or completed else 1
    except Exception as error:
        print(f"TRF inference failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
