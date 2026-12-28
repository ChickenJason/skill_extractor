"""Run a single Skill adjudication request per eligible sentence."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path
import sys
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.checkpoint_log import CheckpointLog  # noqa: E402
from common.concurrent_executor import Performance  # noqa: E402
from common.run_contract import (  # noqa: E402
    RUN_SCHEMA, check_identity, checkpoint_identity, publish_result, require_run, track_progress,
)
from common.io_utils import (  # noqa: E402
    atomic_write_json, atomic_write_jsonl, indexed, load_json, redact_secrets, require,
    required_jsonl, resolve_project_path, sha256_json, utc_now, validate_run_id,
)
from common.qwen_runtime import (  # noqa: E402
    apply_resolved_provider, check_resume_request, inherited_request, create_client, require_credentials,
    validate_settings,
)
from common.reflection_render import USAGE_FIELDS, empty_usage, normalized_usage  # noqa: E402
from common.skill_spans import PARSER_VERSION, parse_stage3_with_annotation  # noqa: E402
from fusion_agent import checkpoints  # noqa: E402
from fusion_agent.aggregation import has_prediction  # noqa: E402
from fusion_agent.executor import execute_fusion  # noqa: E402
from fusion_agent.prompts import render_messages  # noqa: E402
from fusion_agent.sources import freeze_sources  # noqa: E402

REFRESH_SECONDS = 5


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--sources-config", help="JSON with trf and helpfulness run directories")
    parser.add_argument("--model")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1,
                        help="Maximum concurrent sentence requests (default: 1)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resume", action="store_true")
    modes.add_argument("--preview", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)
    if not args.resume and not args.sources_config:
        parser.error("New runs require --sources-config")
    for name in ("limit", "workers"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name} must be positive")
    return args


def _render_prompts(records):
    return [{"idx": r["idx"], "messages": render_messages(r) if has_prediction(r) else []}
            for r in records]


def _new_run(root, args, preview):
    if root.exists():
        raise FileExistsError(f"Run ID already exists: {root}. Use --resume or a new run-id.")
    config = resolve_project_path(PROJECT_ROOT, args.sources_config).resolve()
    snapshot, sources, inherited, provider = freeze_sources(PROJECT_ROOT, config, args.limit)
    model, generation = inherited_request(inherited, args, default_temperature=0.0)
    settings = {"model": model, "generation": generation, "limit": args.limit}
    validate_settings(settings)

    records = snapshot["records"]
    prompts = _render_prompts(records)
    manifest = {
        "schema_version": RUN_SCHEMA, "mode": "fusion", "run_id": args.run_id,
        "parser_version": PARSER_VERSION,
        "sources_config": str(config), "sources": sources, "settings": settings,
        "input_sha256": sha256_json(snapshot),
        "created_at": utc_now(), "status": "preview" if preview else "prepared",
        "planned_logical_calls": sum(bool(p["messages"]) for p in prompts),
    }
    apply_resolved_provider(manifest, provider)
    manifest["config_sha256"] = checkpoint_identity(manifest)
    states = {r["idx"]: checkpoints.initial_state(r) for r in records}
    track_progress(manifest, "fusion", [0] * len(states))
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "input_snapshot.json", snapshot)
    atomic_write_jsonl(root / "prompts.jsonl", prompts)
    atomic_write_jsonl(root / "checkpoints.jsonl", checkpoints.snapshot_rows(states, manifest["config_sha256"]))
    atomic_write_json(root / "manifest.json", manifest)
    return manifest, records, indexed(prompts, "Prompts"), states


def _resume(root, args):
    manifest = load_json(root / "manifest.json")
    require_run(manifest, "fusion")
    require(manifest["run_id"] == args.run_id,
            "Incompatible fusion run. Use a new run-id.")
    check_identity(manifest)
    settings = manifest["settings"]
    validate_settings(settings)
    if args.sources_config:
        config = resolve_project_path(PROJECT_ROOT, args.sources_config).resolve()
        require(config == Path(manifest["sources_config"]), "Resume source path conflicts")
    check_resume_request(args, settings, "temperature")
    snapshot = load_json(root / "input_snapshot.json")
    require(sha256_json(snapshot) == manifest["input_sha256"], "Frozen inputs changed")
    require(snapshot.get("schema_version") == RUN_SCHEMA,
            "Incompatible fusion snapshot. Use a new run-id.")
    records = snapshot["records"]
    by_idx = indexed(records, "Frozen inputs")
    from fusion_agent.sources import check_frozen_sampling
    check_frozen_sampling(manifest, records)
    require(manifest.get("planned_logical_calls") == sum(has_prediction(r) for r in records),
            "Frozen call plan differs")
    prompts = required_jsonl(root, "prompts.jsonl")
    require(by_idx.keys() == prompts.keys(), "Prompt queries differ")
    for idx, record in by_idx.items():
        messages = prompts[idx].get("messages")
        require(isinstance(messages, list) and bool(messages) == has_prediction(record)
                and all(isinstance(msg, dict) and isinstance(msg.get("role"), str)
                        and isinstance(msg.get("content"), str) for msg in messages),
                f"Missing or invalid messages idx={idx}")
    states = checkpoints.load(root, by_idx, manifest["config_sha256"])
    return manifest, records, prompts, states


def _add_usage(summary, usage):
    summary["calls"] += 1
    for key in USAGE_FIELDS:
        summary[key] += usage[key]
    prompt, cached = summary["prompt_tokens"], summary["cached_tokens"]
    summary["uncached_tokens"] = prompt - cached
    summary["cache_hit_rate"] = cached / prompt if prompt else None


def _write_outputs(root, manifest, records, states, *, finished=False):
    """Repair all derived files from saved attempts, including after an interrupted write."""
    predictions, statuses, usage = [], [], []
    total = {"calls": 0, **empty_usage(), "uncached_tokens": 0, "cache_hit_rate": None}
    for record in records:
        idx = record["idx"]
        state = states[idx]
        attempts = state["attempts"]
        predictions.append({"idx": idx, "sentence": record["sentence"],
                            "prediction": state["prediction"]})
        missing = {k: v for k, v in record["source_statuses"].items() if v != "complete"}
        statuses.append({"idx": idx, "status": state["status"], "missing_sources": missing,
                         "error": attempts[-1]["error"] if attempts else None})
        for number, attempt in enumerate(attempts, 1):
            usage.append({"idx": idx, "attempt": number, "status": attempt["status"],
                          "usage": attempt["usage"]})
            _add_usage(total, attempt["usage"])
    positions = (2 * len(s["attempts"]) + int(s["status"] == "complete") for s in states.values())
    track_progress(manifest, "fusion", positions, restoring=True)
    manifest["usage_summary"] = total
    manifest["statuses"] = dict(Counter(s["status"] for s in statuses))
    manifest["partial_inputs"] = sum(bool(s["missing_sources"]) for s in statuses)
    if finished:
        errors = manifest["statuses"].keys() - {"complete"}
        manifest["status"] = "completed_with_errors" if errors else "completed"
        manifest.setdefault("completed_at", utc_now())
    checkpoints.compact(root, states, manifest["config_sha256"])
    publish_result(root, manifest, "predictions.jsonl", predictions)
    publish_result(root, manifest, "statuses.jsonl", statuses)
    atomic_write_jsonl(root / "usage.jsonl", usage)
    atomic_write_json(root / "manifest.json", manifest)


def _call(client, messages, sentence, generation, secrets):
    attempt = {"status": "request_error", "content": None, "error": None, "usage": empty_usage()}
    try:
        raw = client.chat(messages, temperature=generation["temperature"],
                          max_tokens=generation["max_tokens"])
    except Exception as exc:
        attempt["error"] = {"type": type(exc).__name__, "message": redact_secrets(str(exc), secrets)}
        return attempt, None
    try:
        require(isinstance(raw, dict), "Missing model response")
        attempt["content"] = raw.get("content")
        attempt["usage"] = normalized_usage(raw.get("usage"))
        require(isinstance(attempt["content"], str), "Missing model response text")
        prediction, audit, _ = parse_stage3_with_annotation(attempt["content"], sentence)
    except (ValueError, TypeError, AttributeError, OverflowError) as exc:
        attempt["status"] = "format_error"
        attempt["error"] = {"type": type(exc).__name__, "message": redact_secrets(str(exc), secrets)}
        return attempt, None
    attempt.update(status="complete", reconstruction=audit)
    return attempt, prediction


def _execute(root, manifest, records, prompts, states, pending, *, workers, client_factory, progress):
    provider = manifest["provider"]["resolved"]
    api_key, base_url = require_credentials(provider)
    settings = manifest["settings"]
    new_client = partial(create_client, api_key=api_key, base_url=base_url,
                         model={**settings["model"], "provider": provider},
                         generation=settings["generation"], client_factory=client_factory)
    call = partial(_call, generation=settings["generation"], secrets=[api_key])
    log = CheckpointLog(root)
    stats = Performance(workers)

    def refresh():
        manifest["performance"] = {**stats.snapshot(), **log.metrics()}
        atomic_write_json(root / "manifest.json", manifest)

    manifest["status"] = "running"
    manifest.pop("completed_at", None)
    refresh()
    next_refresh = perf_counter() + REFRESH_SECONDS

    def commit(idx, attempt, prediction, client):
        nonlocal next_refresh
        state = states[idx]
        previous = state["status"]
        checkpoints.commit(log, manifest["config_sha256"], state, attempt, prediction)
        stats.record(state["status"], client)
        # Only update counters after the attempt is durable. Full outputs are
        # rebuilt in frozen input order on exit, even if the manifest lags.
        counts = manifest["statuses"]
        counts[previous] -= 1
        if not counts[previous]:
            del counts[previous]
        counts[state["status"]] = counts.get(state["status"], 0) + 1
        _add_usage(manifest["usage_summary"], attempt["usage"])
        if perf_counter() >= next_refresh:
            refresh()
            next_refresh = perf_counter() + REFRESH_SECONDS

    def finish(*, interrupted):
        manifest["performance"] = {**stats.snapshot(), **log.metrics()}
        _write_outputs(root, manifest, records, states, finished=not interrupted)

    with log.compact_on_exit(finish):
        execute_fusion(pending, prompts, new_client=new_client, call=call,
                       commit=commit, stats=stats, progress=progress)


def run(args, *, client_factory=None, progress=None, preview=False):
    validate_run_id(args.run_id)
    preview = preview or args.preview
    require(not (preview and args.resume), "Preview cannot resume an existing run")
    base = PROJECT_ROOT / "output" / "fusion_agent"
    root = (base / ".previews" if preview else base) / args.run_id
    if args.resume:
        manifest, records, prompts, states = _resume(root, args)
    else:
        manifest, records, prompts, states = _new_run(root, args, preview)
    pending = [r for r in records if states[r["idx"]]["status"] in checkpoints.READY]
    _write_outputs(root, manifest, records, states, finished=not preview and not pending)
    if pending and not preview:
        _execute(root, manifest, records, prompts, states, pending,
                 workers=args.workers, client_factory=client_factory, progress=progress)
    errors = set(manifest["statuses"]) - ({"pending"} if preview else {"complete"})
    return {"preview_root" if preview else "run_root": str(root),
            "status": manifest["status"], "statuses": manifest["statuses"],
            "partial_inputs": manifest["partial_inputs"],
            "planned_logical_calls": manifest["planned_logical_calls"], "has_errors": bool(errors)}


def main(argv=None, *, preview=False):
    try:
        args = parse_args(argv)
        progress = None if args.no_progress else lambda msg: print(
            f"[Fusion] {msg}", file=sys.stderr, flush=True)
        result = run(args, progress=progress, preview=preview)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return int(not preview and not args.preview and result["has_errors"])
    except Exception as exc:
        print(f"Fusion failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
