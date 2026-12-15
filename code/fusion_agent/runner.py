"""Run a single Skill adjudication request per eligible sentence."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from bidirectional_interaction.prompts import canonical_prediction, require  # noqa: E402
from bidirectional_interaction.sources import indexed, required_jsonl, validate_settings  # noqa: E402
from common.run_contract import RUN_SCHEMA, check_prompts, prompt_hashes, require_run  # noqa: E402
from common.io_utils import (  # noqa: E402
    atomic_write_json, atomic_write_jsonl, load_json, redact_secrets, resolve_project_path,
    sha256_json, utc_now, validate_run_id,
)
from common.qwen_runtime import (  # noqa: E402
    apply_resolved_provider, create_client, require_credentials, resolve_provider,
)
from common.reflection_render import USAGE_FIELDS, empty_usage, normalized_usage  # noqa: E402
from common.skill_spans import PARSER_VERSION, parse_stage3_with_annotation  # noqa: E402
from fusion_agent.aggregation import has_prediction  # noqa: E402
from fusion_agent.prompts import render_messages  # noqa: E402
from fusion_agent.sources import freeze_sources  # noqa: E402

RETRYABLE = ("request_error", "format_error")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--sources-config", help="JSON with trf and helpfulness run directories")
    parser.add_argument("--model")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--limit", type=int)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resume", action="store_true")
    modes.add_argument("--preview", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)
    if not args.resume and not args.sources_config:
        parser.error("New runs require --sources-config")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    return args


def _initial_state(record):
    status = "pending" if has_prediction(record) else "skipped_source_invalid"
    return {"idx": record["idx"], "status": status, "prediction": None, "attempts": []}


def _config_hash(manifest):
    return sha256_json({key: manifest[key] for key in (
        "run_id", "sources_config", "settings", "sources", "provider", "input_sha256",
        "prompts_sha256", "template_sha256",
    )})


def _template_material():
    return render_messages({"sentence": "<target>", "predictions": {"trf": [], "helpfulness": None}})


def _render_prompts(records):
    return [{"idx": r["idx"], "messages": render_messages(r) if has_prediction(r) else []}
            for r in records]


def _new_run(root, args, preview):
    if root.exists():
        raise FileExistsError(f"Run ID already exists: {root}. Use --resume or a new run-id.")
    config = resolve_project_path(PROJECT_ROOT, args.sources_config).resolve()
    snapshot, sources, inherited, provider = freeze_sources(PROJECT_ROOT, config, args.limit)
    model = dict(inherited["model"])
    generation = dict(inherited["generation"])
    if args.model is not None:
        model["name"] = args.model
    generation["temperature"] = 0.0 if args.temperature is None else args.temperature
    if args.max_tokens is not None:
        generation["max_tokens"] = args.max_tokens
    settings = {"model": model, "generation": generation, "limit": args.limit}
    validate_settings(settings)

    records = snapshot["records"]
    prompts = _render_prompts(records)
    manifest = {
        "schema_version": RUN_SCHEMA, "mode": "fusion", "run_id": args.run_id,
        "parser_version": PARSER_VERSION,
        "sources_config": str(config), "sources": sources, "settings": settings,
        "input_sha256": sha256_json(snapshot), **prompt_hashes(_template_material(), prompts),
        "created_at": utc_now(), "status": "preview" if preview else "prepared",
        "planned_logical_calls": sum(bool(p["messages"]) for p in prompts),
    }
    apply_resolved_provider(manifest, provider)
    manifest["config_sha256"] = _config_hash(manifest)
    states = {r["idx"]: _initial_state(r) for r in records}
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "input_snapshot.json", snapshot)
    atomic_write_jsonl(root / "prompts.jsonl", prompts)
    atomic_write_jsonl(root / "checkpoints.jsonl", states.values())
    atomic_write_json(root / "manifest.json", manifest)
    return manifest, records, indexed(prompts, "Prompts"), states


def _validate_state(record, state):
    idx = record["idx"]
    attempts = state["attempts"]
    require(isinstance(attempts, list), f"Invalid attempts idx={idx}")
    if not attempts:
        require(state == _initial_state(record), f"Invalid initial checkpoint idx={idx}")
        return
    require(has_prediction(record) and state["status"] == attempts[-1]["status"]
            and state["status"] in (*RETRYABLE, "complete")
            and all(a["status"] in RETRYABLE for a in attempts[:-1]),
            f"Invalid checkpoint history idx={idx}")
    if state["status"] == "complete":
        canonical_prediction(record["sentence"], state["prediction"])
    else:
        require(state["prediction"] is None, f"Failed checkpoint has prediction idx={idx}")


def _resume(root, args):
    manifest = load_json(root / "manifest.json")
    require_run(manifest, "fusion")
    require(manifest["run_id"] == args.run_id
            and manifest["parser_version"] == PARSER_VERSION,
            "Incompatible fusion run. Use a new run-id.")
    require(manifest["config_sha256"] == _config_hash(manifest), "Frozen configuration changed")
    settings = manifest["settings"]
    validate_settings(settings)
    if args.sources_config:
        config = resolve_project_path(PROJECT_ROOT, args.sources_config).resolve()
        require(config == Path(manifest["sources_config"]), "Resume source path conflicts")
    for key, value in (("limit", settings["limit"]), ("model", settings["model"]["name"]),
                       ("temperature", settings["generation"]["temperature"]),
                       ("max_tokens", settings["generation"]["max_tokens"])):
        require(getattr(args, key) in (None, value), f"Resume {key} conflicts")
    snapshot = load_json(root / "input_snapshot.json")
    require(sha256_json(snapshot) == manifest["input_sha256"], "Frozen inputs changed")
    require(snapshot.get("schema_version") == RUN_SCHEMA,
            "Incompatible fusion snapshot. Use a new run-id.")
    records = snapshot["records"]
    indices = indexed(records, "Frozen inputs").keys()
    prompts = required_jsonl(root, "prompts.jsonl")
    check_prompts(manifest, _template_material(), list(prompts.values()))
    require(_render_prompts(records) == list(prompts.values()), "Fusion prompts changed. Use a new run-id.")
    states = required_jsonl(root, "checkpoints.jsonl")
    require(indices == prompts.keys() == states.keys(), "Checkpoint queries differ")
    for record in records:
        _validate_state(record, states[record["idx"]])
    return manifest, records, prompts, states


def _write_outputs(root, manifest, records, states):
    """Repair all derived files from saved attempts, including after an interrupted write."""
    predictions, statuses, usage = [], [], []
    total = empty_usage()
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
            for key in USAGE_FIELDS:
                total[key] += attempt["usage"][key]
    prompt, cached = total["prompt_tokens"], total["cached_tokens"]
    manifest["usage_summary"] = {"calls": len(usage), **total, "uncached_tokens": prompt - cached,
                                 "cache_hit_rate": cached / prompt if prompt else None}
    manifest["statuses"] = dict(Counter(s["status"] for s in statuses))
    manifest["partial_inputs"] = sum(bool(s["missing_sources"]) for s in statuses)
    atomic_write_jsonl(root / "predictions.jsonl", predictions)
    atomic_write_jsonl(root / "statuses.jsonl", statuses)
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
    _write_outputs(root, manifest, records, states)
    pending = [r for r in records if states[r["idx"]]["status"] in ("pending", *RETRYABLE)]
    if pending and not preview:
        provider = resolve_provider(manifest)
        settings = manifest["settings"]
        api_key, base_url = require_credentials(provider)
        client = create_client(api_key=api_key, base_url=base_url,
                               model={**settings["model"], "provider": provider},
                               generation=settings["generation"], client_factory=client_factory)
        manifest["status"] = "running"
        manifest.pop("completed_at", None)
        atomic_write_json(root / "manifest.json", manifest)
        for record in pending:
            idx = record["idx"]
            if progress:
                progress(f"idx={idx} requesting...")
            attempt, prediction = _call(client, prompts[idx]["messages"], record["sentence"],
                                        settings["generation"], [api_key])
            state = states[idx]
            state["attempts"].append(attempt)
            state.update(status=attempt["status"], prediction=prediction)
            atomic_write_jsonl(root / "checkpoints.jsonl", states.values())
            _write_outputs(root, manifest, records, states)
            if progress:
                progress(f"idx={idx} status={state['status']}")
    errors = set(manifest["statuses"]) - ({"pending"} if preview else {"complete"})
    if not preview:
        manifest["status"] = "completed_with_errors" if errors else "completed"
        manifest["completed_at"] = utc_now()
        atomic_write_json(root / "manifest.json", manifest)
    return {"preview_root" if preview else "run_root": str(root),
            "status": manifest["status"], "statuses": manifest["statuses"],
            "partial_inputs": manifest["partial_inputs"],
            "planned_logical_calls": manifest["planned_logical_calls"], "has_errors": bool(errors)}


def main(argv=None, *, preview=False):
    try:
        args = parse_args(argv)
        progress = None if args.no_progress else lambda msg: print(f"[Fusion] {msg}", file=sys.stderr)
        result = run(args, progress=progress, preview=preview)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return int(not preview and not args.preview and result["has_errors"])
    except Exception as exc:
        print(f"Fusion failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
