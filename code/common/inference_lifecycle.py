"""Baseline inference: keep attempts as the authoritative, permanent checkpoint."""

import argparse
from functools import partial
import json
import shutil
import sys

from common.consensus.config import consensus_scope
from common.checkpoint_log import CheckpointLog
from common.initial_assessment import SharedAdjudication, build_initial_prompt, validate_initial_evidence
from common.concurrent_executor import Conversation, Performance, execute_conversations
from common.inference_outputs import (
    attempt_identity, finished, latest_attempts, outputs_intact, same_resume_settings, write_result_artifacts,
)
from common.io_utils import atomic_write_json, resolve_project_path, sha256_json, utc_now, validate_run_id
from common.qwen_runtime import apply_resolved_provider, require_resume_provider, resolve_provider
from common.run_contract import (
    apply_query_update, baseline_prompts, bind_checkpoint, checkpoint_identity,
    inference_inputs, read_baseline, track_attempts,
)
from demo_retrieval.cli import check_inputs
from demo_retrieval.core import load_sentences, query_decisions, validate_query_decision
from demo_retrieval.ranking import RANKING_RULES
from self_annotator.config import load_config
from self_annotator.records import annotation_source
from common.provenance import annotation_origin, check_inference_source, validate_prompt


def parse_inference_args(argv, description, branch):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config")
    parser.add_argument(
        "--example-set", dest="demo_input",
        help="Example sentence JSON; its embedding is matched by filename",
    )
    parser.add_argument(
        "--test-set", dest="query_input",
        help="Test sentence JSON; its embedding is matched by filename",
    )
    parser.add_argument(
        "--decisions",
        help="Self-annotation decisions JSONL, required for direct retrieval",
    )
    parser.add_argument("--query-decisions", help="Published target decisions, including a new "
                        "publication for previously abstained targets on --resume")
    if branch == "trf":
        parser.add_argument("--trf-input")
        parser.add_argument("--trf-embeddings")
        parser.add_argument("--trf-top-k", type=int)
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
    check_inputs(parser, args, trf_required=branch == "trf")
    return args


def prompt_records(inputs, args, progress, prepare):
    queries = inputs["queries"][:args.limit]
    total = len(queries)
    interval = max(1, total // 10)
    records = []
    for position, query in enumerate(queries, 1):
        idx = query["idx"]
        target = {**query, "query_decision": validate_query_decision(query, inputs["query_decisions"][idx])}
        records.append({**target, **prepare(target, inputs["by_idx"][idx])})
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
        "config_path": str(config_path),
        "stage1_max_tokens": int(generation["max_tokens"]),
        "model": model, "limit": args.limit,
        "generation": {"temperature": 0.0, "max_tokens": tokens,
                       "timeout_seconds": float(generation["timeout_seconds"]),
                       "max_retries": int(generation["max_retries"])},
    }


def _has_explicit_inputs(args, branch):
    fields = ("demo_input", "query_input", "decisions", "query_decisions", "retrieval_input",
              "demo_embeddings", "query_embeddings", "uncertainty_audit")
    if branch == "trf":
        fields = (*fields, "trf_input", "trf_embeddings")
    return any(getattr(args, field, None) is not None for field in fields)


def _refresh_abstentions(project_root, args, manifest, prompts):
    """Promote only previously skipped records. Never rebuild the shared demonstration set."""
    deferred = [p for p in prompts if p["query_decision"]["status"] == "abstained"]
    if not deferred:
        return
    saved = manifest["settings"]["inputs"]
    original = next(saved[k]["path"] for k in ("query_decisions", "decisions", "snapshot_decisions")
                    if k in saved)
    path = resolve_project_path(project_root, args.query_decisions or original).resolve()
    if not args.query_decisions and not path.is_file():
        return  # Portable snapshot. The caller can supply an updated publication later.
    publication, rows = annotation_source(path)
    decisions = query_decisions(deferred, rows, path, publication, require_five=True)
    origin = annotation_origin(publication)
    for prompt in deferred:
        idx = prompt["idx"]
        decision = decisions[idx]
        if decision is None or decision["status"] == "abstained":
            continue
        stage1 = build_initial_prompt({**prompt, "query_decision": decision})
        update = bind_checkpoint({
            "idx": idx, "sentence": prompt["sentence"], "decision": decision, "stage1": stage1,
            "valid_votes": 5, "origin": origin, "source": str(path),
            "parsed_sha256": publication["parsed_sha256"],
        }, manifest["config_sha256"], "query_update")
        manifest.setdefault("query_updates", {})[str(idx)] = update
        apply_query_update(prompt, update, manifest)


def _check_resume_overrides(project_root, args, branch, manifest, prompts, config, config_path,
                            *, load_inputs, generate, same_inputs):
    """Validate explicitly passed CLI overrides without rerunning retrieval when omitted."""
    saved = manifest["settings"]
    saved_retrieval = saved.get("retrieval", {})
    if args.limit is not None and args.limit != saved.get("limit"):
        raise ValueError("Resume settings differ. Use a new run-id.")
    if args.model is not None and args.model != saved["model"]["name"]:
        raise ValueError("Resume settings differ. Use a new run-id.")
    if branch == "helpfulness" and args.max_tokens is not None:
        if args.max_tokens != saved["generation"]["max_tokens"]:
            raise ValueError("Resume settings differ. Use a new run-id.")
    if args.config is not None:
        expected = _settings(args, branch, config, config_path)
        if expected["stage1_max_tokens"] != saved["stage1_max_tokens"]:
            raise ValueError("Resume settings differ. Use a new run-id.")
        if args.model is None and expected["model"] != saved["model"]:
            raise ValueError("Resume settings differ. Use a new run-id.")
        if (branch != "helpfulness" or args.max_tokens is None) and (
            expected["generation"] != saved["generation"]
        ):
            raise ValueError("Resume settings differ. Use a new run-id.")
    for key in ("neighbors", "examples", "ranking_rule"):
        requested = getattr(args, key)
        if requested is not None and requested != saved_retrieval.get(key):
            raise ValueError("Resume settings differ. Use a new run-id.")
    if branch == "trf" and args.trf_top_k is not None:
        if args.trf_top_k != saved_retrieval.get("trf_top_k"):
            raise ValueError("Resume settings differ. Use a new run-id.")

    deferred_run = manifest.get("query_updates") or any(
        p["query_decision"]["status"] == "abstained" for p in prompts)
    if deferred_run:
        # Re-publishing the same self-annotation run can change both its hashes and
        # the pool of eligible examples. Keep retrieval frozen for every target.
        for name in ("query_input", "demo_input", "decisions", "retrieval_input", "demo_embeddings",
                     "query_embeddings", "uncertainty_audit", "trf_input", "trf_embeddings"):
            requested = getattr(args, name, None)
            if requested is not None and str(resolve_project_path(project_root, requested).resolve()) != (
                    saved["inputs"].get(name, {}).get("path")):
                raise ValueError("Resume inputs differ. Use --query-decisions for repaired targets.")
    if deferred_run or not _has_explicit_inputs(args, branch):
        # Even without CLI flags, if the original query file still sits on disk and was
        # edited in place, reject resuming with stale frozen queries.
        raw_query = saved.get("inputs", {}).get("query_input", {}).get("path")
        if isinstance(raw_query, str) and resolve_project_path(project_root, raw_query).is_file():
            limit = saved.get("limit")
            current_queries = load_sentences(resolve_project_path(project_root, raw_query))[:limit]
            frozen_queries = [{"idx": r["idx"], "sentence": r["sentence"]} for r in prompts]
            if current_queries != frozen_queries:
                raise ValueError("Resume queries or retrieval evidence differ. Use a new run-id.")
        return

    # If the caller explicitly passed input paths on --resume, fill any omitted companion
    # paths from the saved manifest to compare the queries and retrieved evidence.
    saved_inputs = saved.get("inputs", {})
    effective = argparse.Namespace(**vars(args))
    if effective.limit is None:
        effective.limit = saved.get("limit")
    if branch == "trf" and effective.trf_top_k is None:
        effective.trf_top_k = saved_retrieval.get("trf_top_k", 5)
    for key in ("neighbors", "examples", "ranking_rule"):
        if getattr(effective, key) is None:
            setattr(effective, key, saved_retrieval.get(key))
    if effective.retrieval_input is None and "retrieval_input" in saved_inputs and not any(
        getattr(effective, k) is not None for k in ("demo_input", "decisions", "demo_embeddings", "uncertainty_audit")
    ):
        effective.retrieval_input = saved_inputs["retrieval_input"]["path"]
    field_map = ("query_input", "demo_input", "decisions", "query_decisions", "demo_embeddings",
                 "query_embeddings", "uncertainty_audit")
    if branch == "trf":
        field_map = (*field_map, "trf_input", "trf_embeddings")
    for name in field_map:
        if getattr(effective, name, None) is None and name in saved_inputs:
            if effective.retrieval_input is not None and name in (
                "demo_input", "decisions", "demo_embeddings", "query_embeddings", "uncertainty_audit"
            ):
                continue
            setattr(effective, name, saved_inputs[name]["path"])

    current_settings = _settings(effective, branch, config, config_path)
    if args.config is None:
        current_settings["stage1_max_tokens"] = saved["stage1_max_tokens"]
        # Preserve frozen model/generation when --config/--model/--max-tokens were omitted.
        if args.model is None:
            current_settings["model"] = saved["model"]
        if branch != "helpfulness" or args.max_tokens is None:
            current_settings["generation"] = saved["generation"]
    inputs = load_inputs(project_root, effective)
    paths = inputs["paths"]
    retrieval = {**inputs["parameters"], **inputs["ranking_metadata"]}
    if branch == "trf":
        retrieval["trf_top_k"] = effective.trf_top_k
    else:
        retrieval["source"] = str(paths.get("retrieval_input", "direct"))
    current_settings.update(upstream=inputs["upstream"],
                            inputs={name: {"path": str(p)} for name, p in paths.items()},
                            retrieval=retrieval)
    check_inference_source(current_settings, branch)
    if not same_resume_settings(saved, current_settings):
        raise ValueError("Resume settings differ. Use a new run-id.")
    if inputs["queries"][:effective.limit] != [
        {"idx": p["idx"], "sentence": p["sentence"]} for p in prompts
    ]:
        raise ValueError("Resume queries or retrieval evidence differ. Use a new run-id.")
    generated = generate(inputs, effective, render=False)
    if not same_inputs(inference_inputs(prompts), generated):
        raise ValueError("Resume queries or retrieval evidence differ. Use a new run-id.")


@consensus_scope()
def run_inference(project_root, args, branch, *, load_inputs, generate, same_inputs,
                  run_conversation, require_credentials, create_client, append_attempt, progress):
    validate_run_id(args.run_id)
    root = project_root / "output" / f"{branch}_inference" / args.run_id
    if root.exists() and not args.resume:
        raise FileExistsError(f"Run ID already exists: {root}. Use --resume or a new run-id.")
    for field in ("workers", "limit", "trf_top_k" if branch == "trf" else "max_tokens"):
        value = getattr(args, field)
        if value is not None and value < 1:
            raise ValueError(f"--{field.replace('_', '-')} must be positive")
    config_rel = args.config or "config/self_annotator_qwen.json"
    path = resolve_project_path(project_root, config_rel).resolve()
    config = load_config(path)

    if args.resume:
        prompt_path = root / "prompts" / "records.json"
        if not (root / "manifest.json").is_file() or not prompt_path.is_file():
            raise FileNotFoundError(f"Cannot resume without manifest and prompt snapshot: {root}")
        manifest = read_baseline(root, branch)
        if "status" not in manifest:
            raise ValueError("Missing inference status. Use a new run-id.")
        if manifest.get("run_id") != root.name:
            raise ValueError("Resume settings differ. Use a new run-id.")
        saved_settings = manifest["settings"]
        model_dict = {
            **saved_settings["model"],
            "name": args.model or saved_settings["model"]["name"],
        }
        if args.config is not None:
            require_resume_provider(manifest, model_dict, config)
            provider = manifest["provider"]["resolved"]
        else:
            provider = manifest["provider"]["resolved"]
        model = {**model_dict, "provider": provider}
        prompts = baseline_prompts(root, manifest)
        for record in prompts:
            validate_prompt(record, branch)
            validate_initial_evidence(record)
        _check_resume_overrides(
            project_root, args, branch, manifest, prompts, config, path,
            load_inputs=load_inputs, generate=generate, same_inputs=same_inputs,
        )
        _refresh_abstentions(project_root, args, manifest, prompts)
        return execute_inference(
            root, prompts, manifest, workers=args.workers, resume=True,
            credentials=lambda: require_credentials(model),
            create_client=partial(create_client, model=model, generation=saved_settings["generation"]),
            run_conversation=run_conversation, append_attempt=append_attempt, progress=progress,
        )

    if branch == "trf" and args.trf_top_k is None:
        args = argparse.Namespace(**{**vars(args), "trf_top_k": 5})
    settings = _settings(args, branch, config, path)
    model = {**settings["model"], "provider": resolve_provider(settings["model"], config)}
    if progress:
        progress("Loading and validating sentences, decisions, and vectors...")
    inputs = load_inputs(project_root, args)
    paths = inputs["paths"]
    retrieval = {**inputs["parameters"], **inputs["ranking_metadata"]}
    if branch == "trf":
        retrieval["trf_top_k"] = args.trf_top_k
    else:
        retrieval["source"] = str(paths.get("retrieval_input", "direct"))
    settings.update(upstream=inputs["upstream"], retrieval=retrieval,
                    inputs={name: {"path": str(p)} for name, p in paths.items()})
    check_inference_source(settings, branch)
    if progress:
        if branch == "helpfulness" and "decisions" in inputs["paths"]:
            progress(f"Using self-annotation decisions: {inputs['paths']['decisions']}")
        trfs = f"TRFs={len(inputs['trf_words'])}, " if branch == "trf" else ""
        progress(f"Inputs ready: queries={len(inputs['queries'])}, "
                 f"eligible_examples={inputs['eligible_examples']}, {trfs}dimension={inputs['dimension']}")
    generated = generate(inputs, args, progress)
    for record in generated:
        validate_prompt(record, branch)
    credentials = (require_credentials(model) if any(
        r["query_decision"]["status"] != "abstained" for r in generated) else None)
    prompts, manifest = prepare_inference(
        root, branch, generated, settings, inputs, model, config,
        base_url=credentials[1] if credentials else None, workers=args.workers,
    )
    return execute_inference(
        root, prompts, manifest, workers=args.workers, resume=False,
        credentials=lambda: credentials,
        create_client=partial(create_client, model=model, generation=settings["generation"]),
        run_conversation=run_conversation, append_attempt=append_attempt, progress=progress,
    )


def preview_inference(project_root, args, branch, *, load_inputs, generate):
    """Build offline prompt records in a new preview directory, without online setup."""
    validate_run_id(args.run_id)
    if args.resume:
        raise ValueError("--resume is only for online inference")
    inputs = load_inputs(project_root, args)
    records = generate(inputs, args)
    root = project_root / "output" / f"{branch}_inference" / ".previews" / args.run_id
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "prompts" / "records.json", records)
    result = {"preview_root": str(root), "queries": len(records)}
    if branch == "helpfulness":
        result["resolved_inputs"] = {key: str(path) for key, path in inputs["paths"].items()}
    return result


def inference_main(argv, label, parse_args, run, *, preview=False):
    try:
        args = parse_args(argv)

        def report(message):
            print(f"[{label}] {message}", file=sys.stderr, flush=True)

        result = run(args) if preview else run(args, progress=None if args.no_progress else report)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if preview else int(not finished(result["statuses"], result["expected_queries"]))
    except Exception as error:
        operation = "preview" if preview else "inference"
        print(f"{label} {operation} failed: {error}", file=sys.stderr)
        return 1


def prepare_inference(root, branch, generated, settings, inputs, model, config,
                      *, base_url=None, workers=1):
    path = root / "prompts" / "records.json"
    status = "running" if generated else "prepared"
    manifest = {
        "mode": "inference", "branch": branch,
        "run_id": root.name, "created_at": utc_now(), "status": status,
        "settings": settings, "input_sha256": sha256_json(inference_inputs(generated)),
        "vector_dimension": inputs["dimension"],
        "eligible_examples": inputs["eligible_examples"],
    }
    apply_resolved_provider(manifest, model, config, name=config["provider"]["name"])
    if base_url is not None:
        manifest["provider"]["base_url"] = base_url
    manifest["config_sha256"] = checkpoint_identity(manifest)
    track_attempts(manifest, "inference", generated, [], {})
    if generated:
        manifest["performance"] = {**Performance(workers).snapshot(), "checkpoint_writes": 0, "checkpoint_seconds": 0.0}
    root.mkdir(parents=True, exist_ok=False)
    try:
        atomic_write_json(path, generated)
        atomic_write_json(root / "manifest.json", manifest)
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return generated, manifest


def execute_inference(root, prompts, manifest, *, workers, resume=False, credentials, create_client,
                      run_conversation, append_attempt, progress):
    """Share commit, recovery and output timing across TRF and Helpfulness."""
    log = CheckpointLog(root, filename="attempts.jsonl", append=append_attempt)
    latest, attempts = latest_attempts(log.path, prompts, manifest)
    active = [p for p in prompts if p["query_decision"]["status"] != "abstained"]
    pending = [Conversation(p) for p in active if latest.get(p["idx"], {}).get("status") != "complete"]
    manifest_path = root / "manifest.json"

    def report(message):
        if progress:
            progress(message)

    def publish(*, interrupted=False):
        # Rebuild all four aligned files and count historical usage only once.
        summary = write_result_artifacts(root, prompts, attempts, latest, manifest=manifest)
        manifest["summary"] = summary
        if not interrupted:
            complete = finished(summary["statuses"], len(prompts))
            manifest["status"] = "completed" if complete else "completed_with_errors"
            if pending or "completed_at" not in manifest:
                manifest["completed_at"] = utc_now()
        atomic_write_json(manifest_path, manifest)

    ready_message = (f"Online inference: total={len(prompts)}, "
                     f"already_complete={len(active) - len(pending)}, pending={len(pending)}, "
                     f"skipped_abstained={len(prompts) - len(active)}")
    if not pending:
        report(ready_message)
        if resume and outputs_intact(root, manifest, len(prompts)):
            report(f"No eligible queries pending; output={root}")
            return {"run_root": str(root), **manifest["summary"]}
        # A previous process may have died after its last append or midway through
        # publishing. No credentials or clients are needed to repair the outputs.
        if resume:
            manifest["resumed_at"] = utc_now()
        publish()
        report(f"No eligible queries pending; output={root}")
        return {"run_root": str(root), **manifest["summary"]}

    api_key, base_url = credentials()
    performance = Performance(workers)
    if resume or manifest.get("status") != "running" or manifest["provider"].get("base_url") != base_url:
        if resume:
            manifest["resumed_at"] = utc_now()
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
        attempt.update(attempt_identity(manifest))
        if "query_update_sha256" in task.record:
            attempt["query_update_sha256"] = task.record["query_update_sha256"]
        with log.commit(bind_checkpoint(attempt, manifest["config_sha256"])):
            attempts.append(attempt)
            latest[idx] = attempt

    def finish(*, interrupted):
        manifest["performance"] = {**performance.snapshot(), **log.metrics()}
        publish(interrupted=interrupted)

    with log.compact_on_exit(finish):
        report(ready_message)
        adjudication = SharedAdjudication(root.parent.parent / "shared_stage1", manifest, latest)
        execute_conversations(
            pending, create_client=partial(create_client, api_key=api_key, base_url=base_url),
            run_conversation=partial(run_conversation, initial=adjudication),
            generation=manifest["settings"]["generation"],
            secrets=[api_key], progress=progress, performance=performance, commit=commit,
        )
    summary = manifest["summary"]
    report(f"Run finished: statuses={summary['statuses']}; output={root}")
    return {"run_root": str(root), **summary}
