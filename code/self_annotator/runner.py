"""Single entry point for prompt generation and the self-annotation stages."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from self_annotator.config import load_config  # noqa: E402
from common.io_utils import (  # noqa: E402
    SelfAnnotationRunPaths, atomic_write_json, atomic_write_jsonl, build_self_annotation_run_paths,
    load_json, read_jsonl, resolve_project_path, sha256_file, sha256_json,
)
from self_annotator import ask_qwen, consensus, parse_answers, selection  # noqa: E402
from self_annotator.generate_prompts import (  # noqa: E402
    generate_prompts,
    load_prompt_template,
    validate_records,
)
from self_annotator.records import ARTIFACTS, frozen_records  # noqa: E402
from self_annotator.validator import validate_outputs  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/self_annotator_qwen.json")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--input", required=True, help="Sentence JSON file, required even on resume")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    ask_qwen.add_workers_argument(parser)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    if not args.input.strip():
        parser.error("--input must be a non-empty file path")
    return args


def _file_stamps(paths: SelfAnnotationRunPaths) -> dict:
    """Identify cached projections and verify the source log even after a same-size replacement."""
    stamps = {}
    for name in ("raw/responses.jsonl", "aggregated/aggregation_audit.jsonl", *ARTIFACTS.values()):
        path = paths.root / name
        if path.is_file():
            stamps[name] = sha256_file(path)
    summary_path = paths.selected / "summary.json"
    if summary_path.is_file():
        stat = summary_path.stat()
        stamps["selected/summary.json"] = [stat.st_size, stat.st_mtime_ns]
    return stamps


def _merge(path, fresh, changed, indexes):
    """Replace whole sentences, including rows that disappeared on retry."""
    if changed == indexes:
        return fresh
    previous = load_json(path) if path.suffix == ".json" else read_jsonl(path)
    unchanged = indexes - changed
    fresh.extend(row for row in previous if row["idx"] in unchanged)
    return sorted(fresh, key=lambda row: (row["idx"], row.get("sample_index", 0)))


def _aggregation_cache_current(cache):
    return (cache.get("vote_basis") == consensus.VOTE_BASIS
            and cache.get("aggregation_output_version") == consensus.AGGREGATION_OUTPUT_VERSION)


def _publish(paths, manifest, latest, cache, stamps, sampled=None):
    # Publish the cache last. A crash during any earlier write leaves that file stale.
    saved = cache.get("files", {})

    def current(*names):
        return all(name in stamps and stamps[name] == saved.get(name) for name in names)

    old = cache.get("responses", {})
    if latest is None:
        # A missing projection does not invalidate the raw stage.
        fingerprints = old
        indexes = {int(idx) for idx in old}
        changed = set()
    else:
        indexes = set(latest)
        # Only the rows just appended can differ when the previous log was intact.
        # After an interrupted run, compare the latest raw rows against the last publication.
        candidates = sampled if current("raw/responses.jsonl") else indexes
        fingerprints = old.copy()
        changed = set()
        for idx in candidates:
            digest = sha256_json(latest[idx])
            if digest != old.get(str(idx)):
                changed.add(idx)
                fingerprints[str(idx)] = digest
    parsed_path = paths.parsed / "samples.jsonl"
    consensus_path = paths.aggregated / "consensus.jsonl"
    parsed = decisions = None

    parse_all = not current("parsed/samples.jsonl")
    if changed or parse_all:
        if latest is None:
            latest, _ = ask_qwen.load_latest_query_records(
                paths.raw / "responses.jsonl", manifest, frozen_records(paths.root, manifest),
            )
        dirty = indexes if parse_all else changed
        fresh = parse_answers.parse_raw_records([latest[idx] for idx in sorted(dirty)])
        parsed = _merge(parsed_path, fresh, dirty, indexes)
        atomic_write_jsonl(parsed_path, parsed)

    # Never merge new rows into a previous layout. Parsed answers can still be reused.
    rebuild_decisions = not _aggregation_cache_current(cache)
    aggregate_all = rebuild_decisions or not current(
        "aggregated/consensus.jsonl", "aggregated/aggregation_audit.jsonl",
        "aggregated/uncertainty_audit.jsonl",
    )
    if changed or aggregate_all:
        dirty = indexes if aggregate_all else changed
        if parsed is None:
            parsed = read_jsonl(parsed_path)
        fresh = consensus.aggregate_records(
            [row for row in parsed if row["idx"] in dirty], manifest["settings"]["aggregation"],
        )
        decisions, audit, uncertainty = (
            _merge(paths.aggregated / name, rows, dirty, indexes)
            for name, rows in zip(("consensus.jsonl", "aggregation_audit.jsonl", "uncertainty_audit.jsonl"), fresh)
        )
        consensus.write_aggregation_outputs(paths.aggregated, decisions, audit, uncertainty)

    select_all = rebuild_decisions or not current("selected/decisions.jsonl", "selected/annotations.json")
    settings = manifest["settings"]
    if changed or select_all:
        dirty = indexes if select_all else changed
        if decisions is None:
            decisions = read_jsonl(consensus_path)
        formal, selected = selection.select_annotations([row for row in decisions if row["idx"] in dirty])
        selection.write_selection_outputs(
            paths.selected,
            _merge(paths.selected / "annotations.json", formal, dirty, indexes),
            _merge(paths.selected / "decisions.jsonl", selected, dirty, indexes),
            annotation_schema=settings["annotation_schema"], consensus_schema=settings["consensus_schema"],
            dataset_id=settings["dataset_id"], source_sha256=settings["input_sha256"],
        )
    elif not current("selected/summary.json"):
        selection.write_selection_summary(
            paths.selected, load_json(paths.selected / "annotations.json"),
            read_jsonl(paths.selected / "decisions.jsonl"),
            settings["annotation_schema"], settings["consensus_schema"],
        )

    files = _file_stamps(paths)
    hashes = {key: files[name] for key, name in ARTIFACTS.items()}
    if changed or select_all or any(manifest.get(k) != v for k, v in hashes.items()):
        manifest.update(hashes)
        result = validate_outputs(paths, manifest)
    else:
        result = cache["result"]
    manifest["postprocessing"] = {
        "parser_version": parse_answers.PARSER_VERSION,
        "vote_basis": consensus.VOTE_BASIS,
        "aggregation_output_version": consensus.AGGREGATION_OUTPUT_VERSION,
        "responses": fingerprints,
        "files": files,
        "result": result,
    }
    atomic_write_json(paths.manifest, manifest)
    return result


def run(args: argparse.Namespace) -> dict[str, object]:
    import shutil

    config_path = resolve_project_path(PROJECT_ROOT, args.config).resolve()
    input_path = resolve_project_path(PROJECT_ROOT, args.input).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"--input must point to an existing JSON file: {input_path}")
    value = load_config(config_path)
    if args.limit is not None and args.limit < 0:
        raise ValueError("--limit must be non-negative")
    config = ask_qwen.RuntimeConfig(value)
    if not args.resume or args.validate_only:
        template = load_prompt_template(resolve_project_path(PROJECT_ROOT, config["prompt"]["template"]))
    if args.validate_only:
        records = validate_records(load_json(input_path))[:args.limit]
        return {"status": "validated", "records": len(records), "input": str(input_path)}

    paths = build_self_annotation_run_paths(PROJECT_ROOT, config["output"], args.run_id)
    prompt_path = paths.prompts / "records.json"
    previous = None
    cache, stamps = {}, {}
    if args.resume:
        if not paths.manifest.is_file():
            raise FileNotFoundError(f"Cannot resume without manifest: {paths.manifest}")
        if not prompt_path.is_file():
            raise FileNotFoundError(f"Cannot resume without prompt snapshot: {prompt_path}")
        raw_manifest = load_json(paths.manifest)
        saved_settings = raw_manifest.get("settings") if isinstance(raw_manifest, dict) else None
        effective_limit = (
            args.limit if args.limit is not None
            else (saved_settings.get("limit") if isinstance(saved_settings, dict) else None)
        )
        prompts = ask_qwen.validate_prompt_records(load_json(prompt_path))
        settings = ask_qwen.settings_payload(
            prompt_input_path=prompt_path, source_input_path=input_path,
            records=prompts, config=config, limit=effective_limit,
        )
        previous = ask_qwen.load_resume_manifest(paths, settings, config, raw_manifest=raw_manifest)
        ask_qwen.validate_source_alignment(input_path, prompts, effective_limit)
        cache = previous.get("postprocessing", {})
        if (not isinstance(cache, dict) or cache.get("parser_version") != parse_answers.PARSER_VERSION
                or not isinstance(cache.get("files"), dict) or not isinstance(cache.get("responses"), dict)
                or not isinstance(cache.get("result"), dict)
                or len(cache["responses"]) != settings["selected_count"]
                or "raw/responses.jsonl" not in cache["files"]
                or any(name not in cache["files"] for name in ARTIFACTS.values())
                or cache["result"].get("decisions_sha256") != cache["files"]["selected/decisions.jsonl"]):
            cache = {}
        stamps = _file_stamps(paths)
        if previous["status"] == "completed" and cache:
            # Earlier runs tracked three optional reports. Ignore their stamps on resume.
            saved = cache["files"].copy()
            for stage in ("raw", "parsed", "aggregated"):
                saved.pop(f"{stage}/summary.json", None)
            if (_aggregation_cache_current(cache) and saved == stamps
                    and all(previous.get(k) == stamps[name] for k, name in ARTIFACTS.items())):
                return cache["result"]
            if saved.get("raw/responses.jsonl") == stamps.get("raw/responses.jsonl"):
                return _publish(paths, previous, None, cache, stamps)
    else:
        if paths.root.exists():
            raise FileExistsError(f"Run directory already exists: {paths.root}. Use --resume or another run-id.")
        source_sha256 = sha256_file(input_path)
        records = validate_records(load_json(input_path))[:args.limit]
        prompts = generate_prompts(records, template)
        base_url = config.credentials[1] if prompts else None
        paths.root.mkdir(parents=True, exist_ok=False)
        try:
            atomic_write_json(prompt_path, prompts)
            settings = ask_qwen.settings_payload(
                prompt_input_path=prompt_path, source_input_path=input_path,
                source_input_sha256=source_sha256, records=prompts,
                config=config, limit=args.limit,
            )
            previous = ask_qwen.create_manifest(
                paths, settings=settings, config=config, base_url=base_url,
                records=prompts, status="running" if prompts else "prepared",
            )
        except BaseException:
            shutil.rmtree(paths.root, ignore_errors=True)
            raise

    manifest, latest, sampled = ask_qwen.sample_run(
        paths, config, prompts, settings, previous=previous, resumed=args.resume,
        fail_fast=args.fail_fast, workers=args.workers,
    )
    return _publish(paths, manifest, latest, cache, stamps, sampled)


def main() -> int:
    args = parse_args()
    try:
        result = run(args)
        print(result)
        return 0
    except Exception as error:
        print(f"Self annotator failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
