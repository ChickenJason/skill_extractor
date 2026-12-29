"""Run TRF evidence, reflection, or independent sampling with answer voting."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "code") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "code"))

from common.io_utils import (  # noqa: E402
    append_jsonl, atomic_write_json, atomic_write_jsonl, load_json, read_recoverable_jsonl, require,
    resolve_project_path, utc_now, validate_run_id,
)
from common.qwen_runtime import (  # noqa: E402
    apply_resolved_provider, check_resume_request, inherited_request, create_client, require_credentials, require_resume_provider,
    validate_settings,
)
from common.skill_spans import PARSER_VERSION, canonical_prediction, parse_response_with_reconstruction  # noqa: E402
from common.reflection_checkpoints import publish_groups  # noqa: E402
from common.reflection_render import empty_usage  # noqa: E402
from common.reflection_state import validate_reflection_metadata  # noqa: E402
from common.run_contract import (  # noqa: E402
    RUN_SCHEMA, bind_checkpoint, check_identity, check_interaction_inputs,
    checked_checkpoint, checkpoint_identity, interaction_input_digest, publish_result, require_run, track_attempts,
)
from trf_interaction.AskQwen_interaction import check_stage4_response, run_stage4  # noqa: E402
from trf_interaction.reflection_runner import (  # noqa: E402
    resolve_workspace_settings, revision_preview, run_mixed_reflections, validate_workspace_snapshot,
)
from trf_interaction.core import (  # noqa: E402
    VARIANTS, changed_spans, cohort, groups, prompt_record,
    schedule, source_errors,
)
from trf_interaction.reflection import (  # noqa: E402
    freeze_prompts, prepare_group_states, has_errors,
)
from trf_interaction.sources import freeze_sources, validate_history, validate_snapshot  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--trf-run", help="TRF source directory (required for a new run)")
    parser.add_argument("--helpfulness-run", help="Helpfulness source directory")
    # None distinguishes omitted options from explicit resume conflicts.
    parser.add_argument("--variant", choices=("all", *VARIANTS, "multi_sample"))
    parser.add_argument("--scope", choices=("both", "all", "disagree"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--reflection-rounds", type=int, help="Additional Stage 2 and 3 rounds (default: 1; 0 keeps baseline)")
    parser.add_argument("--reflection-workspace", choices=("latest", "revision_focus"),
                        help="TRF reflection context (default: latest, resume: frozen strategy)")
    parser.add_argument("--samples", type=int, help="Independent complete TRF samples per query (multi_sample only; default: 5)")
    parser.add_argument("--workers", type=int,
                        help="Maximum simultaneous conversations (multi_sample or self_reflection, default: 1)")
    parser.add_argument("--temperature", type=float, help="Sampling temperature (multi_sample only; default: 0.7)")
    parser.add_argument("--reaggregate-from", help="Offline re-vote an existing multi_sample directory into a new run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)
    if args.reflection_rounds is not None and args.reflection_rounds < 0:
        parser.error("--reflection-rounds must be nonnegative")
    if args.reflection_workspace is not None and args.variant not in (None, "self_reflection", "all"):
        parser.error("--reflection-workspace requires a self_reflection group")
    if args.samples is not None and args.samples < 1:
        parser.error("--samples must be a positive integer")
    if args.workers is not None:
        if args.workers < 1:
            parser.error("--workers must be positive")
        # An implicit resume resolves the variant from the manifest in run().
        if args.reaggregate_from or not (
            args.variant in ("multi_sample", "self_reflection") or (args.resume and args.variant is None)
        ):
            parser.error("--workers requires --variant multi_sample or self_reflection")
    if args.reaggregate_from:
        if args.resume or args.variant not in (None, "multi_sample") or any(getattr(args, key) is not None for key in (
                "trf_run", "helpfulness_run", "scope", "limit", "model", "max_tokens", "reflection_rounds",
                "reflection_workspace", "samples", "temperature")):
            parser.error("--reaggregate-from accepts only a new --run-id, optional multi_sample variant and --no-progress")
        return args
    if not args.resume:
        variant = args.variant or "all"
        if variant == "multi_sample":
            if not args.trf_run:
                parser.error("New runs require --trf-run")
            if args.scope not in (None, "all") or args.helpfulness_run or args.reflection_rounds is not None:
                parser.error("multi_sample supports scope=all and no Helpfulness/reflection options")
            return args
        if args.samples is not None or args.temperature is not None:
            parser.error("--samples and --temperature require --variant multi_sample")
        scope = args.scope or ("all" if variant == "self_reflection" else "both")
        if not args.trf_run:
            parser.error("New runs require --trf-run")
        if (variant != "self_reflection" or scope != "all") and not args.helpfulness_run:
            parser.error("Evidence modes and disagree/both scopes require --helpfulness-run")
        if args.reflection_rounds is not None and variant not in ("all", "self_reflection"):
            parser.error("--reflection-rounds requires a self_reflection group")
    return args


def _path(value: str) -> Path:
    return resolve_project_path(PROJECT_ROOT, value).resolve()


def _validate_settings(settings: dict[str, Any], sources: dict[str, Any]) -> None:
    groups(settings["variant"], settings["scope"])
    reflects = settings["variant"] == "all"
    rounds = settings.get("reflection_rounds")
    require((type(rounds) is int and rounds >= 0) if reflects else rounds is None,
            "Invalid reflection round configuration")
    require("helpfulness" in sources, "Selected groups require a Helpfulness source")
    validate_settings(settings)


def _prepare(args: argparse.Namespace, saved_manifest, *, preview: bool):
    for name in ("limit", "max_tokens"):
        require(getattr(args, name) is None or getattr(args, name) > 0, f"--{name} must be positive")
    require(args.reflection_rounds is None or type(args.reflection_rounds) is int
            and args.reflection_rounds >= 0, "--reflection-rounds must be nonnegative")
    base = PROJECT_ROOT / "output" / "trf_interaction"
    root = (base / ".previews" if preview else base) / args.run_id
    if args.resume:
        require(not preview, "Offline preview does not accept --resume")
        manifest = require_run(saved_manifest, "trf_interaction", "trf")
        require(manifest["run_id"] == args.run_id, "Incompatible interaction manifest")
        settings = manifest["settings"]
        if settings["variant"] == "all":
            validate_reflection_metadata(manifest, mixed=True)
        snapshot = load_json(root / "input_snapshot.json")
        validate_snapshot(snapshot)
        _validate_settings(settings, snapshot["sources"])
        pack = validate_workspace_snapshot(args, settings, snapshot)
        require(manifest.get("sources") == snapshot["sources"]
                and manifest.get("retrieval") == snapshot["parameters"]
                and settings["limit"] == snapshot["limit"]
                and settings == snapshot.get("interaction_settings"), "Manifest differs from frozen inputs")
        check_resume_request(args, settings, "variant", "scope", "reflection_rounds")
        for arg, branch in ((args.trf_run, "trf"), (args.helpfulness_run, "helpfulness")):
            require(arg is None or str(_path(arg)) == snapshot["sources"].get(branch, {}).get("path"),
                    "Resume source path conflicts with frozen source")
        selected_groups = groups(settings["variant"], settings["scope"])
        require(manifest["groups"] == selected_groups, "Resume group list differs")
        evidence_groups = [g for g in selected_groups if not g.startswith("self_reflection_")]
        expected_cohort = cohort(snapshot["records"], evidence_groups, 0)
        require(load_json(root / "cohort.json") == expected_cohort, "Frozen cohort differs")
        check_interaction_inputs(manifest, snapshot["records"])
        prepared = {}
        for group in evidence_groups:
            rows = load_json(root / group / "prompts" / "records.json")
            require(isinstance(rows, list) and len(rows) == len(snapshot["records"]),
                    f"Missing query records for {group}")
            for row, record in zip(rows, snapshot["records"]):
                status = schedule(record, group)
                require(row["idx"] == record["idx"] and row["sentence"] == record["sentence"]
                        and row["scheduled_status"] == status, f"Query or schedule differs for {group}")
                if status == "pending":
                    validate_history(row["messages"], record["trf_history"], stage4=True)
                else:
                    require(row["messages"] == [], f"Unexpected messages for skipped query in {group}")
            prepared[group] = rows
            require((root / group / "attempts.jsonl").is_file(), f"Missing attempt log for {group}")
        require_resume_provider(
            manifest, settings["model"], snapshot["sources"]["trf"].get("manifest"),
        )
        reflection_states = prepare_group_states(
            root, snapshot["records"], [g for g in selected_groups if g.startswith("self_reflection_")],
            settings["reflection_rounds"], manifest, resume=True, revision_pack=pack,
        )
        if not reflection_states:
            check_identity(manifest)
        return root, snapshot, manifest, reflection_states, prepared
    if root.exists():
        raise FileExistsError(f"Run ID already exists: {root}. Use --resume or a new run-id.")
    snapshot = freeze_sources(_path(args.trf_run), _path(args.helpfulness_run) if args.helpfulness_run else None,
                              limit=args.limit)
    inherited = snapshot["sources"]["trf"]["manifest"]["settings"]
    model, generation = inherited_request(inherited, args)
    variant = args.variant or "all"
    rounds = (1 if args.reflection_rounds is None else args.reflection_rounds) if variant == "all" else None
    settings = {"variant": variant, "scope": args.scope or "both",
                "limit": args.limit, "reflection_rounds": rounds, "model": model, "generation": generation}
    _validate_settings(settings, snapshot["sources"])
    selected_groups = groups(settings["variant"], settings["scope"])
    manifest = {"schema_version": RUN_SCHEMA, "mode": "trf_interaction", "branch": "trf",
                "parser_version": PARSER_VERSION, "run_id": args.run_id, "created_at": utc_now(),
                "status": "preview" if preview else "prepared", "settings": settings,
                "groups": selected_groups, "sources": snapshot["sources"],
                "retrieval": snapshot["parameters"], "provider": {"api_key": "<redacted>", "base_url": None}}
    apply_resolved_provider(
        manifest, model, snapshot["sources"]["trf"].get("manifest"),
    )
    evidence_groups = [g for g in selected_groups if not g.startswith("self_reflection_")]
    reflection_groups = [g for g in selected_groups if g.startswith("self_reflection_")]
    if reflection_groups:
        manifest["reflection_version"] = resolve_workspace_settings(args, settings, snapshot)
        freeze_prompts(snapshot["records"], rounds or 0, reflection_groups)
        manifest["reflection_usage"] = {"usage_all_attempts": empty_usage(), "usage_requests": []}
    snapshot["interaction_settings"] = deepcopy(settings)
    # Exclusive creation prevents accidental overwrite of another experiment.
    prepared_prompts = {g: [prompt_record(r, g) for r in snapshot["records"]]
                        for g in evidence_groups}
    manifest["input_sha256"] = interaction_input_digest(snapshot["records"])
    manifest["config_sha256"] = checkpoint_identity(manifest)
    for group in evidence_groups:
        track_attempts(manifest, group, snapshot["records"], [], {})
    pack = validate_workspace_snapshot(args, settings, snapshot)
    reflection_states = prepare_group_states(root, snapshot["records"], reflection_groups, rounds,
                                             manifest, revision_pack=pack)
    root.mkdir(parents=True, exist_ok=False)
    try:
        atomic_write_json(root / "input_snapshot.json", snapshot)
        atomic_write_json(root / "cohort.json", cohort(snapshot["records"], evidence_groups, 0))
        for group in evidence_groups:
            atomic_write_json(root / group / "prompts" / "records.json",
                              prepared_prompts[group])
            atomic_write_jsonl(root / group / "attempts.jsonl", [])
        if reflection_states:
            publish_groups(root, reflection_states, manifest)
        else:
            atomic_write_json(root / "manifest.json", manifest)
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return root, snapshot, manifest, reflection_states, prepared_prompts


def _attempts(root: Path, records: list[dict[str, Any]], group: str, identity):
    by_id = {r["idx"]: r for r in records}
    latest = {}

    def validate(attempt: dict[str, Any]) -> None:
        idx = attempt.get("idx")
        checked_checkpoint(attempt, identity, group)
        require(set(attempt) == {"idx", "created_at", "status", "messages", "responses", "parsed",
                                 "prediction", "error", "reconstruction", "elapsed_ms"}
                and type(attempt["elapsed_ms"]) is int and attempt["elapsed_ms"] >= 0
                and all(isinstance(attempt[k], dict) and set(attempt[k]) == {"stage4"}
                        for k in ("responses", "parsed")), f"{group}: invalid attempt fields idx={idx}")
        require(type(idx) is int and idx in by_id, f"{group}: unknown attempt idx")
        require(schedule(by_id[idx], group) == "pending", f"{group}: attempt for skipped query")
        validate_history(attempt["messages"], by_id[idx]["trf_history"], stage4=True)
        status = attempt.get("status")
        require(status in ("complete", "format_error", "request_error"), f"{group}: invalid attempt status")
        raw = attempt["responses"]["stage4"]
        parsed = attempt["parsed"]["stage4"]
        if raw is not None:
            try:
                check_stage4_response(raw)
            except ValueError as error:
                raise ValueError(f"{group}: invalid response metadata idx={idx}") from error
        if status == "complete":
            require(raw is not None, f"{group}: invalid response idx={idx}")
            canonical_prediction(by_id[idx]["sentence"], attempt["prediction"])
            prediction, audit = parse_response_with_reconstruction("stage3", raw["content"], by_id[idx]["sentence"])
            require(attempt.get("prediction") == prediction and parsed == {**prediction, "reconstruction": audit}
                    and attempt.get("reconstruction") == audit and attempt.get("error") is None,
                    f"{group}: corrupt successful attempt")
        else:
            require(attempt.get("prediction") is None and parsed is None
                    and isinstance(attempt.get("error"), dict) and attempt["error"].get("stage") == "stage4",
                    f"{group}: invalid failed attempt")
            require((status == "request_error" and raw is None)
                    or (status == "format_error" and raw is not None),
                    f"{group}: missing failed response")
        require(latest.get(idx, {}).get("status") != "complete", f"{group}: attempted a completed query again")
        latest[idx] = attempt

    attempts, repair = read_recoverable_jsonl(root / group / "attempts.jsonl", validate)
    return attempts, latest, repair


def _write_group(root: Path, records: list[dict[str, Any]], group: str,
                 attempts: list[dict[str, Any]], latest: dict[int, Any], frozen, manifest) -> dict[str, Any]:
    predictions, prompts, statuses, process = [], [], [], []
    counts: Counter = Counter()
    changed_count = 0
    for record in records:
        idx = record["idx"]
        prepared = frozen[idx]
        attempt = latest.get(idx)
        status = attempt["status"] if attempt else prepared["scheduled_status"]
        baseline = record["trf"]["prediction"]
        skipped = status.startswith("skipped_")
        prediction = baseline if skipped else (attempt["prediction"] if attempt else None)
        origin = "trf_stage3" if skipped else ("stage4" if status == "complete" else "none")
        delta = changed_spans(baseline, prediction) if baseline is not None and prediction is not None else None
        changed = bool(delta["added"] or delta["removed"]) if delta is not None else None
        changed_count += int(status == "complete" and changed is True)
        counts[status] += 1
        predictions.append({"idx": idx, "sentence": record["sentence"], "prediction": prediction})
        messages = attempt["messages"] if attempt else prepared["messages"]
        prompts.append({"idx": idx, "prompts": {"stage4": messages[-1]["content"] if messages else None}})
        statuses.append({"idx": idx, "status": status, "error": attempt["error"] if attempt else None})
        process.append({"idx": idx, "parser_version": PARSER_VERSION,
                        "group": group, "baseline_prediction": baseline, "prediction_origin": origin,
                        "eligible": record["eligible"], "baseline_disagreement": record["disagrees"],
                        "source_errors": source_errors(record, group), "changed": changed,
                        "changed_spans": delta, "messages": attempt["messages"] if attempt else [],
                        "responses": attempt["responses"] if attempt else {"stage4": None},
                        "parsed": attempt["parsed"] if attempt else {"stage4": None},
                        "reconstruction": attempt["reconstruction"] if attempt else {"status": "not_attempted"},
                        "elapsed_ms": attempt["elapsed_ms"] if attempt else None,
                        "created_at": attempt["created_at"] if attempt else None,
                        "source_record": {"path": "../input_snapshot.json", "idx": idx}})
    summary = _group_summary(records, group, attempts, counts, changed_count)
    for filename, rows in (("predictions.jsonl", predictions), ("prompts.jsonl", prompts),
                           ("statuses.jsonl", statuses), ("process.jsonl", process)):
        publish_result(root, manifest, f"{group}/{filename}", rows)
    atomic_write_json(root / group / "summary.json", summary)
    return summary


def _group_summary(records, group, attempts, counts, changed_count):
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    requests, unknown_requests, client_ms = 0, 0, 0
    for attempt in attempts:
        raw = attempt["responses"]["stage4"]
        number = (raw if raw is not None else attempt["error"]).get("attempts")
        if type(number) is int and number >= 1:
            requests += number
        else:
            unknown_requests += 1
        if raw is not None:
            for key in usage:
                usage[key] += raw.get("usage", {}).get(key, 0)
            client_ms += raw.get("latency_ms", 0)
    summary = {"updated_at": utc_now(), "expected_queries": len(records), "statuses": dict(counts),
               "planned_logical_calls": cohort(records, [group], 0)["planned_logical_calls"],
               "eligible_queries": sum(not source_errors(r, group) for r in records),
               "selected_queries": sum(schedule(r, group) == "pending" for r in records),
               "logical_calls_all_attempts": len(attempts), "client_request_attempts_known": requests,
               "calls_with_unknown_request_count": unknown_requests,
               "successful_responses": sum(a["responses"]["stage4"] is not None for a in attempts),
               "prediction_changes": changed_count, "skipped_queries": sum(v for k, v in counts.items() if k.startswith("skipped_")),
               "format_errors_all_attempts": sum(a["status"] == "format_error" for a in attempts),
               "request_errors_all_attempts": sum(a["status"] == "request_error" for a in attempts),
               "usage_all_attempts": usage, "client_latency_ms_all_attempts": client_ms,
               "elapsed_ms_all_attempts": sum(a["elapsed_ms"] for a in attempts)}
    return summary


def _write_summary(root: Path, snapshot: dict[str, Any], manifest: dict[str, Any], summaries: dict[str, Any]):
    total_fields = ("logical_calls_all_attempts", "client_request_attempts_known", "calls_with_unknown_request_count",
                    "successful_responses", "prediction_changes", "skipped_queries", "format_errors_all_attempts",
                    "request_errors_all_attempts", "client_latency_ms_all_attempts", "elapsed_ms_all_attempts")
    statuses: Counter = Counter()
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for summary in summaries.values():
        statuses.update(summary["statuses"])
        for key in usage:
            usage[key] += summary["usage_all_attempts"][key]
    result = {"updated_at": utc_now(), "cohort": cohort(snapshot["records"], list(summaries),
                                                      manifest["settings"]["reflection_rounds"] or 0),
              "groups": summaries, "statuses": dict(statuses), "usage_all_attempts": usage,
              **{k: sum(s[k] for s in summaries.values()) for k in total_fields}}
    atomic_write_json(root / "summary.json", result)
    manifest["summary"] = {k: v for k, v in result.items() if k != "groups"}
    atomic_write_json(root / "manifest.json", manifest)
    return result


def run(args: argparse.Namespace, *, client_factory: Callable[..., Any] | None = None,
        progress: Callable[[str], None] | None = None, preview: bool = False) -> dict[str, Any]:
    validate_run_id(args.run_id)
    sampling = bool(args.reaggregate_from) or args.variant == "multi_sample"
    saved = None
    variant = args.variant
    if args.resume:
        require(not preview, "Offline preview does not accept --resume")
        saved = load_json(PROJECT_ROOT / "output" / "trf_interaction" / args.run_id / "manifest.json")
        require(isinstance(saved, dict) and saved.get("mode") in (
            "multi_sample", "self_reflection", "trf_interaction",
        ), "Invalid run mode. Use a new run-id.")
        if variant is None:
            sampling = saved["mode"] == "multi_sample"
            variant = "self_reflection" if saved["mode"] == "self_reflection" else None
    if args.reflection_workspace is not None:
        effective = variant or "all"
        if saved and saved["mode"] == "trf_interaction":
            require(isinstance(saved.get("settings"), dict), "Invalid interaction settings")
            effective = saved["settings"].get("variant")
        require(not sampling and effective in ("self_reflection", "all"),
                "--reflection-workspace requires a self_reflection group")
    if sampling:
        from trf_interaction.sampling_runner import run as run_sampling
        return run_sampling(args, project_root=PROJECT_ROOT, client_factory=client_factory,
                            progress=progress, preview=preview)
    require(args.workers is None or variant == "self_reflection",
            "--workers requires a multi_sample or self_reflection run")
    require(args.samples is None and args.temperature is None,
            "--samples and --temperature require a multi_sample run")
    if variant == "self_reflection":
        from trf_interaction.reflection_runner import run as run_reflection
        return run_reflection(args, project_root=PROJECT_ROOT, credentials=require_credentials,
                              client_factory=client_factory, progress=progress, preview=preview,
                              saved_manifest=saved)

    def report(text):
        if progress is not None:
            progress(text)
    report("Validating source records or frozen interaction snapshot...")
    root, snapshot, manifest, reflection_states, prepared = _prepare(args, saved, preview=preview)
    records = snapshot["records"]
    frozen = {g: {p["idx"]: p for p in prompts} for g, prompts in prepared.items()}
    identity = manifest["config_sha256"]
    states = {}
    repairs = []
    for g in frozen:
        if args.resume:
            attempts, latest, repair = _attempts(root, records, g, identity)
            states[g] = (attempts, latest)
            repairs.append(repair)
        else:
            states[g] = ([], {})
    for group, (attempts, latest) in states.items():
        track_attempts(manifest, group, records, attempts, latest, restoring=args.resume)
    # No recovery writes until every evidence log and reflection group has passed.
    if args.resume and reflection_states:
        publish_groups(root, reflection_states, manifest, recovering=True)
    for repair in repairs:
        repair()
    summaries = {}

    def publish(groups):
        for group in groups:
            if group in summaries:
                track_attempts(manifest, group, records, *states[group])
            summaries[group] = _write_group(root, records, group, *states[group], frozen[group], manifest)
        return _write_summary(root, snapshot, manifest, summaries)

    summary = publish(states)
    report(f"Cohort: N={summary['cohort']['N']}, D={summary['cohort']['D']}, "
           f"planned calls={summary['cohort']['planned_logical_calls']}")
    if preview:
        return {"preview_root": str(root), **summary, **revision_preview(manifest, reflection_states)}
    pending = [(g, r) for g in states for r in records
               if schedule(r, g) == "pending" and states[g][1].get(r["idx"], {}).get("status") != "complete"]
    pending_reflections = sum(s.has_pending() for rows in reflection_states.values() for s in rows.values())
    if pending or pending_reflections:
        client_model = {**manifest["settings"]["model"], "provider": manifest["provider"]["resolved"]}
        api_key, base_url = require_credentials(client_model)
        client = create_client(api_key=api_key, base_url=base_url, model=client_model,
                               generation=manifest["settings"]["generation"], client_factory=client_factory)
        manifest["provider"]["base_url"] = base_url
        manifest["status"] = "running"
        if args.resume:
            manifest["resumed_at"] = utc_now()
        atomic_write_json(root / "manifest.json", manifest)
        # Each attempt is durable immediately. Batch the full result files.
        dirty = set()
        try:
            for position, (group, record) in enumerate(pending, 1):
                attempts, latest = states[group]
                idx = record["idx"]
                report(f"{position}/{len(pending) + pending_reflections} {group} idx={idx} stage4 requesting...")
                attempt = run_stage4(client, frozen[group][idx],
                                     manifest["settings"]["generation"], secrets=[api_key])
                append_jsonl(root / group / "attempts.jsonl", bind_checkpoint(attempt, identity, group))
                attempts.append(attempt)
                latest[idx] = attempt
                dirty.add(group)
                report(f"{group} idx={idx} stage4 status={attempt['status']}")
                if position % 32 == 0:
                    summary = publish(dirty)
                    dirty.clear()
        finally:
            if dirty:
                summary = publish(dirty)
        if pending_reflections:
            run_mixed_reflections(root, manifest, reflection_states, client, api_key, progress)
    errors = sum(summary["statuses"].get(s, 0) for s in ("format_error", "request_error", "pending"))
    errors = bool(errors) or any(has_errors(rows) for rows in reflection_states.values())
    manifest["status"] = "completed_with_errors" if errors else "completed"
    manifest["completed_at"] = utc_now()
    if pending_reflections:
        publish_groups(root, reflection_states, manifest)
    else:
        atomic_write_json(root / "manifest.json", manifest)
    report(f"Finished: {manifest['status']}; output={root}")
    return {"run_root": str(root), **summary, "has_errors": errors}


def main(argv=None, *, preview=False) -> int:
    try:
        args = parse_args(argv)
        progress = None if args.no_progress else lambda text: print(f"[TRF interaction] {text}", file=sys.stderr, flush=True)
        result = run(args, progress=progress, preview=preview)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(not preview and result["has_errors"])
    except Exception as error:
        print(f"TRF interaction failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
