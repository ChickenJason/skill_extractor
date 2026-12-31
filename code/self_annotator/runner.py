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
from common.consensus.config import consensus_scope  # noqa: E402
from common.run_contract import require_run  # noqa: E402
from common.io_utils import (  # noqa: E402
    SelfAnnotationRunPaths, atomic_write_json, atomic_write_jsonl, build_self_annotation_run_paths,
    load_json, read_jsonl, resolve_project_path, sha256_file, sha256_json, utc_now,
)
from self_annotator import ask_qwen, consensus, parse_answers, selection  # noqa: E402
from self_annotator.generate_prompts import (  # noqa: E402
    generate_prompts,
    load_prompt_template,
    validate_records,
)
from self_annotator.records import ARTIFACTS, AttemptLog, verify_publication  # noqa: E402
from self_annotator.validator import _validate_artifacts, _validate_files  # noqa: E402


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
    for name in ("raw/responses.jsonl", "raw/sample_attempts.jsonl", "selected/summary.json", *ARTIFACTS):
        path = paths.root / name
        if path.is_file():
            stamps[name] = sha256_file(path)
    return stamps


def _expected_stamps(manifest):
    return {
        **manifest["results_sha256"],
        "raw/responses.jsonl": manifest["raw_sha256"],
        "raw/sample_attempts.jsonl": manifest["attempts_sha256"],
        "selected/summary.json": manifest["postprocessing"]["summary_sha256"],
    }


def _merge(path, fresh, changed, indexes):
    """Replace whole sentences, including rows that disappeared on retry."""
    if changed == indexes:
        return fresh
    previous = load_json(path) if path.suffix == ".json" else read_jsonl(path)
    unchanged = indexes - changed
    fresh.extend(row for row in previous if row["idx"] in unchanged)
    return sorted(fresh, key=lambda row: (row["idx"], row.get("sample_index", 0)))


def _publish(paths, manifest, latest, cache, stamps):
    saved = {}
    if cache.get("vote_basis") == consensus.VOTE_BASIS:
        saved.update(manifest.get("results_sha256", {}))
        if "summary_sha256" in cache:
            saved["selected/summary.json"] = cache["summary_sha256"]

    def current(*names):
        return all(name in stamps and stamps[name] == saved.get(name) for name in names)

    old = cache.get("responses", {})
    indexes = set(latest)
    fingerprints = {str(i): sha256_json(latest[i]) for i in indexes}
    changed = {i for i in indexes if fingerprints[str(i)] != old.get(str(i))}
    parsed_path = paths.parsed / "samples.jsonl"
    consensus_path = paths.aggregated / "consensus.jsonl"
    parsed = decisions = projections = None

    parse_all = not current("parsed/samples.jsonl")
    if changed or parse_all:
        dirty = indexes if parse_all else changed
        fresh = parse_answers.parse_raw_records([latest[idx] for idx in sorted(dirty)])
        parsed = _merge(parsed_path, fresh, dirty, indexes)
        atomic_write_jsonl(parsed_path, parsed)

    settings = manifest["settings"]
    aggregate_all = not current(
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
        projections = decisions, audit, uncertainty
        consensus.write_aggregation_outputs(paths.aggregated, *projections)

    select_all = not current("selected/decisions.jsonl", "selected/annotations.json")
    if changed or select_all:
        dirty = indexes if select_all else changed
        if decisions is None:
            decisions = read_jsonl(consensus_path)
        formal, selected = selection.select_annotations([row for row in decisions if row["idx"] in dirty])
        selection.write_selection_outputs(
            paths.selected,
            _merge(paths.selected / "annotations.json", formal, dirty, indexes),
            _merge(paths.selected / "decisions.jsonl", selected, dirty, indexes),
            dataset_id=settings["dataset_id"], source_sha256=settings["input_sha256"],
        )
    elif not current("selected/summary.json"):
        selection.write_selection_summary(
            paths.selected, load_json(paths.selected / "annotations.json"),
            read_jsonl(paths.selected / "decisions.jsonl"),
        )

    files = _file_stamps(paths)
    hashes = {name: files[name] for name in ARTIFACTS}
    if manifest["publication_status"] == "published" and manifest.get("results_sha256") != hashes:
        raise ValueError("Reconstruction differs from published hashes")
    failed = any(row["status"] != "complete" for row in latest.values())
    manifest.update(results_sha256=hashes, publication_status="published", completed_at=utc_now(),
                    status="completed_with_errors" if failed else "completed")
    manifest["postprocessing"] = {
        "vote_basis": consensus.VOTE_BASIS,
        "responses": fingerprints,
        "summary_sha256": files["selected/summary.json"],
    }
    require_run(manifest, "self_annotation")
    result = _validate_artifacts(paths, manifest, expected_aggregation=projections, publishing=True)
    verify_publication(manifest)
    atomic_write_json(paths.manifest, manifest)
    return result


@consensus_scope()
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
    paths = build_self_annotation_run_paths(PROJECT_ROOT, config["output"], args.run_id)
    if not args.resume:
        template = load_prompt_template(resolve_project_path(PROJECT_ROOT, config["prompt"]["template"]))
    if args.validate_only and not (args.resume or paths.root.exists()):
        records = validate_records(load_json(input_path))[:args.limit]
        return {"status": "validated", "records": len(records)}

    journal = None
    prompt_path = paths.prompts / "records.json"
    previous = None
    cache, stamps = {}, {}
    if args.resume or args.validate_only:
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
        phase = previous["publication_status"]
        if args.validate_only and phase == "published":
            _validate_files(paths, previous, prompts=prompts)
            return {"status": "validated", "records": len(prompts)}
        cache = previous.get("postprocessing", {})
        journal = AttemptLog(paths.root, previous, prompts).replay(repair=not args.validate_only)
        if args.validate_only:
            return {"status": "validated", "records": len(prompts)}
        stamps = _file_stamps(paths)
        if phase == "published":
            expected = _expected_stamps(previous)
            if any(expected.get(name) != digest for name, digest in stamps.items()):
                raise ValueError("File differs from the published run")
            if not any(journal.pending()):
                if expected == stamps:
                    summary = load_json(paths.selected / "summary.json")
                    return {
                        "run_id": previous["run_id"],
                        "status": "valid",
                        "records": previous["settings"]["selected_count"],
                        "formal": summary["formal_annotations"],
                        "dataset_id": previous["settings"]["dataset_id"],
                    }
                return _publish(paths, previous, journal.records(), cache, stamps)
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

    manifest, latest = ask_qwen.sample_run(
        paths, config, prompts, previous=previous, resumed=args.resume,
        fail_fast=args.fail_fast, workers=args.workers, journal=journal,
    )
    return _publish(paths, manifest, latest, cache, stamps)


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
