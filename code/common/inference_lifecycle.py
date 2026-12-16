"""Baseline inference: keep attempts as the authoritative, permanent checkpoint."""

import argparse
from functools import partial
import json
import sys

from common.checkpoint_log import CheckpointLog
from common.concurrent_executor import Conversation, Performance, execute_conversations
from common.inference_outputs import (
    attempt_identity, latest_attempts, same_resume_settings, write_result_artifacts,
)
from common.io_utils import atomic_write_json, resolve_project_path, utc_now, validate_run_id
from common.qwen_runtime import apply_resolved_provider, require_resume_provider, resolve_provider
from common.run_contract import (
    RUN_SCHEMA, baseline_prompts, bind_checkpoint, checkpoint_identity, prompt_hashes, read_baseline, track_attempts,
)
from common.skill_spans import PARSER_VERSION
from demo_retrieval.cli import check_inputs
from demo_retrieval.ranking import RANKING_RULES, RANKING_VERSION
from self_annotator.config import load_config


def parse_inference_args(argv, description, branch):
    parser = argparse.ArgumentParser(description=description)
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
    parser.add_argument("--decisions", help="Override automatic latest completed matching self-annotation run")
    if branch == "trf":
        parser.add_argument("--trf-input", required=True)
        parser.add_argument("--trf-embeddings", required=True)
        parser.add_argument("--trf-top-k", type=int, default=5)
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
    parser.add_argument("--workers", type=int, default=1,
                        help="Maximum simultaneous conversations (default: 1)")
    parser.add_argument("--model")
    if branch == "helpfulness":
        parser.add_argument("--max-tokens", type=int,
                            help="Maximum output tokens per stage (default: at least 4096)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-progress", action="store_true", help="Suppress progress on stderr")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    check_inputs(parser, args, decisions_required=branch == "trf")
    return args


def prompt_records(inputs, args, progress, prepare):
    queries = inputs["queries"][:args.limit]
    total = len(queries)
    interval = max(1, total // 10)
    records = []
    for position, query in enumerate(queries, 1):
        idx = query["idx"]
        records.append({"idx": idx, "sentence": query["sentence"],
                        **prepare(query, inputs["by_idx"][idx])})
        if progress and (position == 1 or position == total or position % interval == 0):
            progress(f"Prompts/retrieval {position}/{total} idx={idx}")
    return records


def _settings(args, branch, config, config_path):
    generation = config["generation"]
    model = {"name": args.model or config["model"]["name"], "enable_thinking": False,
             "structured_output": True}
    if not isinstance(model["name"], str) or not model["name"].strip():
        raise ValueError("Model name must be non-empty")
    tokens = int(generation["max_tokens"])
    if branch == "helpfulness":
        tokens = args.max_tokens if args.max_tokens is not None else max(4096, tokens)
    return {
        "parser_version": PARSER_VERSION, "config_path": str(config_path),
        "model": model, "limit": args.limit,
        "generation": {"temperature": 0.0, "max_tokens": tokens,
                       "timeout_seconds": float(generation["timeout_seconds"]),
                       "max_retries": int(generation["max_retries"])},
    }


def run_inference(project_root, args, branch, *, load_inputs, generate, templates, same_snapshot,
                  run_conversation, require_credentials, create_client, append_attempt, progress):
    validate_run_id(args.run_id)
    root = project_root / "output" / f"{branch}_inference" / args.run_id
    if root.exists() and not args.resume:
        raise FileExistsError(f"Run ID already exists: {root}. Use --resume or a new run-id.")
    for field in ("workers", "limit", "trf_top_k" if branch == "trf" else "max_tokens"):
        value = getattr(args, field)
        if value is not None and value < 1:
            raise ValueError(f"--{field.replace('_', '-')} must be positive")
    path = resolve_project_path(project_root, args.config).resolve()
    config = load_config(path, inference=True)
    settings = _settings(args, branch, config, path)
    model = {**settings["model"], "provider": resolve_provider(settings["model"], config)}
    credentials = None if args.resume else require_credentials(model)
    if progress:
        progress("Loading and validating sentences, decisions, and vectors...")
    inputs = load_inputs(project_root, args)
    paths = inputs["paths"]
    retrieval = {k: inputs["parameters"][k] for k in ("neighbors", "examples", "ranking_rule")}
    retrieval.update(ranking_version=RANKING_VERSION, tie_break="score_desc, similarity_desc, idx_asc")
    if branch == "trf":
        retrieval["trf_top_k"] = args.trf_top_k
    else:
        retrieval["source"] = str(paths.get("retrieval_input", "direct"))
    settings.update(inputs={name: {"path": str(path)} for name, path in paths.items()}, retrieval=retrieval)
    if progress:
        if branch == "helpfulness" and "decisions" in inputs["paths"]:
            progress(f"Using self-annotation decisions: {inputs['paths']['decisions']}")
        trfs = f"TRFs={len(inputs['trf_words'])}, " if branch == "trf" else ""
        progress(f"Inputs ready: queries={len(inputs['queries'])}, "
                 f"eligible_examples={inputs['eligible_examples']}, {trfs}dimension={inputs['dimension']}")
    prompts, manifest = prepare_inference(
        root, branch, generate(inputs, args, progress), templates, settings, inputs, model, config,
        resume=args.resume, same_snapshot=same_snapshot,
    )
    return execute_inference(
        root, prompts, manifest, workers=args.workers,
        credentials=lambda: credentials if credentials is not None else require_credentials(model),
        create_client=partial(create_client, model=model, generation=settings["generation"]),
        run_conversation=run_conversation, append_attempt=append_attempt, progress=progress,
    )


def inference_main(argv, label, parse_args, run):
    try:
        args = parse_args(argv)

        def report(message):
            print(f"[{label}] {message}", file=sys.stderr, flush=True)

        result = run(args, progress=None if args.no_progress else report)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(result["statuses"].get("complete") != result["expected_queries"])
    except Exception as error:
        print(f"{label} inference failed: {error}", file=sys.stderr)
        return 1


def prepare_inference(root, branch, generated, templates, settings, inputs, model, config,
                      *, resume, same_snapshot):
    templates = templates(generated)
    path = root / "prompts" / "records.json"
    if resume:
        if not (root / "manifest.json").is_file() or not path.is_file():
            raise FileNotFoundError(f"Cannot resume without manifest and prompt snapshot: {root}")
        manifest = read_baseline(root, branch)
        if (manifest.get("run_id") != root.name
                or not same_resume_settings(manifest.get("compatibility"), settings)):
            raise ValueError("Resume settings differ. Use a new run-id.")
        require_resume_provider(manifest, model, config)
        prompts = baseline_prompts(root, manifest, templates)
        if not same_snapshot(prompts, generated):
            raise ValueError("Resume prompts differ. Use a new run-id.")
        manifest["resumed_at"] = utc_now()
        return prompts, manifest

    manifest = {
        "schema_version": RUN_SCHEMA, "mode": "inference", "branch": branch,
        "run_id": root.name, "created_at": utc_now(), "status": "running",
        "compatibility": settings, **prompt_hashes(templates, generated),
        "vector_dimension": inputs["dimension"],
        "eligible_examples": inputs["eligible_examples"],
    }
    apply_resolved_provider(manifest, model, config, name=config["provider"]["name"])
    manifest["config_sha256"] = checkpoint_identity(manifest)
    track_attempts(manifest, "inference", generated, [], {})
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(path, generated)
    return generated, manifest


def execute_inference(root, prompts, manifest, *, workers, credentials, create_client,
                      run_conversation, append_attempt, progress):
    """Share commit, recovery and output timing across TRF and Helpfulness."""
    log = CheckpointLog(root, filename="attempts.jsonl", append=append_attempt)
    latest, attempts = latest_attempts(log.path, prompts, manifest)
    pending = [Conversation(p) for p in prompts if latest.get(p["idx"], {}).get("status") != "complete"]
    manifest_path = root / "manifest.json"

    def report(message):
        if progress:
            progress(message)

    def publish(*, interrupted=False):
        # Rebuild all four aligned files and count historical usage only once.
        summary = write_result_artifacts(root, prompts, attempts, latest, manifest=manifest)
        manifest["summary"] = summary
        if not interrupted:
            complete = summary["statuses"].get("complete", 0) == len(prompts)
            manifest["status"] = "completed" if complete else "completed_with_errors"
            if pending or "completed_at" not in manifest:
                manifest["completed_at"] = utc_now()
        atomic_write_json(manifest_path, manifest)

    ready_message = (f"Online inference: total={len(prompts)}, "
                     f"already_complete={len(prompts) - len(pending)}, pending={len(pending)}")
    if not pending:
        report(ready_message)
        # A previous process may have died after its last append or midway through
        # publishing. No credentials or clients are needed to repair the outputs.
        publish()
        report(f"All queries already complete; output={root}")
        return {"run_root": str(root), **manifest["summary"]}

    api_key, base_url = credentials()
    performance = Performance(workers)
    manifest["provider"]["base_url"] = base_url
    manifest["status"] = "running"
    manifest.pop("completed_at", None)
    manifest.pop("summary", None)
    manifest["performance"] = {**performance.snapshot(), **log.metrics()}
    atomic_write_json(manifest_path, manifest)

    def commit(task, attempt):
        idx = task.record["idx"]
        if attempt["idx"] != idx:
            raise ValueError(f"Unexpected attempt for idx={idx}")
        attempt.update(attempt_identity(manifest, task.record))
        with log.commit(bind_checkpoint(attempt, manifest["config_sha256"])):
            attempts.append(attempt)
            latest[idx] = attempt

    def finish(*, interrupted):
        manifest["performance"] = {**performance.snapshot(), **log.metrics()}
        publish(interrupted=interrupted)

    with log.compact_on_exit(finish):
        report(ready_message)
        execute_conversations(
            pending, create_client=partial(create_client, api_key=api_key, base_url=base_url),
            run_conversation=run_conversation, generation=manifest["compatibility"]["generation"],
            secrets=[api_key], progress=progress, performance=performance, commit=commit,
        )
    summary = manifest["summary"]
    report(f"Run finished: statuses={summary['statuses']}; output={root}")
    return {"run_root": str(root), **summary}
