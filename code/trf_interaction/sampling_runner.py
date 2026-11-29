"""Independent TRF samples with current checkpoints and prediction-only aggregation."""

from copy import deepcopy
from pathlib import Path

from common.io_utils import atomic_write_json, atomic_write_jsonl, load_json, read_jsonl, resolve_project_path, validate_run_id
from common.qwen_runtime import create_client, require_credentials
from common.skill_spans import PARSER_VERSION
from common.skill_prompts import ensure_trf_stage3_boundary_guidance
from trf_inference.AskQwen_trf import STAGES, run_conversation
from trf_interaction.sources import indexed, required_jsonl, require, validate_generation
from trf_interaction.voting import (
    DEFAULT_IOU_THRESHOLD, VOTING_VERSION, vote_samples, voting_configuration, validated_prediction,
)

SAMPLING_VERSION = "skill-trf-multi-sample-v2-stage3-boundaries"
GROUP = "multi_sample_all"


def _validate_settings(settings, version):
    require(settings["variant"] == "multi_sample" and settings["scope"] == "all", "Unsupported sampling mode")
    require(type(settings["samples"]) is int and settings["samples"] > 0, "--samples must be positive")
    require(settings["limit"] is None or type(settings["limit"]) is int and settings["limit"] > 0, "--limit must be positive")
    validate_generation(settings["model"], settings["generation"])
    require(version == VOTING_VERSION, "Unsupported voting version; create a new multi-sample run")
    require(settings.get("voting") == voting_configuration(settings["samples"], settings.get("iou_threshold")),
            "Unsupported or changed voting configuration")


def _validate_records(records):
    by_id = indexed(records, "sampling inputs")
    require(bool(by_id), "Empty sampling inputs")
    for record in records:
        require(isinstance(record["sentence"], str) and record["sentence"].strip(), "Missing target sentence")
        require(all(isinstance(record["prompts"].get(s), str) and record["prompts"][s].strip() for s in STAGES),
                "Missing original three-stage prompts")
    return sorted(records, key=lambda r: r["idx"])


def _source_inputs(source, limit):
    predictions = required_jsonl(source, "predictions.jsonl")
    statuses = required_jsonl(source, "statuses.jsonl")
    prompts = indexed(load_json(source / "prompts/records.json"), "TRF prompts")
    records = []
    for idx in sorted(predictions)[:limit]:
        query, saved = predictions[idx], prompts[idx]
        require(saved["sentence"] == query["sentence"], f"TRF prompt sentence differs idx={idx}")
        records.append({"idx": idx, "sentence": query["sentence"], "prompts": deepcopy(saved["prompts"]),
                        "baseline_status": statuses[idx]["status"], "baseline_prediction": query["prediction"]})
    records = _validate_records(records)
    for record in records:
        record["prompts"]["stage3"] = ensure_trf_stage3_boundary_guidance(record["prompts"]["stage3"])
    return records


def _empty_checkpoints(records, count):
    return {r["idx"]: [{"idx": r["idx"], "sample_id": i, "status": "pending", "prediction": None, "error": None}
                      for i in range(1, count + 1)] for r in records}


def _load_checkpoints(root, records, count):
    states = _empty_checkpoints(records, count)
    by_id = {r["idx"]: r for r in records}
    path = root / GROUP / "checkpoints.jsonl"
    require(path.is_file(), "Missing sampling checkpoints")
    seen = set()
    for row in read_jsonl(path):
        idx, number = row.get("idx"), row.get("sample_id")
        require(type(idx) is int and idx in states and type(number) is int and 1 <= number <= count,
                "Invalid checkpoint idx/sample_id")
        key = (idx, number)
        require(key not in seen, "Duplicate sampling checkpoint")
        seen.add(key)
        status = row.get("status")
        require(status in ("complete", "request_error", "format_error", "pending"), "Invalid checkpoint status")
        prediction = row.get("prediction")
        if status == "complete":
            prediction = validated_prediction(prediction, by_id[idx]["sentence"], idx)
            require(prediction is not None, "Invalid saved sample prediction")
        else:
            require(prediction is None, "Unsuccessful sample has a prediction")
        error = row.get("error")
        error = {k: error[k] for k in ("stage", "type", "message") if k in error} if isinstance(error, dict) else None
        states[idx][number - 1] = {"idx": idx, "sample_id": number, "status": status,
                                 "prediction": prediction, "error": error if status.endswith("_error") else None}
    require(len(seen) == len(records) * count, "Missing sampling checkpoint slots")
    return states


def _load_run(root):
    manifest = load_json(root / "manifest.json")
    require(manifest.get("mode") == "multi_sample" and manifest.get("schema_version") == 2
            and manifest.get("sampling_version") == SAMPLING_VERSION
            and manifest.get("parser_version") == PARSER_VERSION, "Incompatible multi-sample manifest")
    _validate_settings(manifest["settings"], manifest["voting_version"])
    snapshot = load_json(root / "input_snapshot.json")
    records = _validate_records(snapshot["records"])
    states = _load_checkpoints(root, records, manifest["settings"]["samples"])
    return manifest, records, states


def _save_checkpoints(root, states):
    atomic_write_jsonl(root / GROUP / "checkpoints.jsonl", (row for rows in states.values() for row in rows))


def _project(record, rows, manifest):
    pending = any(row["status"] == "pending" for row in rows)
    prediction = None
    if not pending:
        count = manifest["settings"]["samples"]
        prediction = vote_samples(rows, count, sentence=record["sentence"], idx=record["idx"],
                                  baseline=record["baseline_prediction"] if record["baseline_status"] == "complete" else None,
                                  configuration=manifest["settings"]["voting"])
    status = "pending" if pending else "complete" if prediction is not None else "technical_error"
    return ({"idx": record["idx"], "sentence": record["sentence"], "prediction": prediction},
            {"idx": record["idx"], "status": status,
             "has_errors": any(row["status"] in ("request_error", "format_error") for row in rows)})


def _write_outputs(root, outputs):
    atomic_write_jsonl(root / GROUP / "predictions.jsonl", (pair[0] for pair in outputs.values()))
    atomic_write_jsonl(root / GROUP / "statuses.jsonl", (pair[1] for pair in outputs.values()))


def _new_manifest(run_id, settings, source, *, preview=False):
    return {"schema_version": 2, "mode": "multi_sample", "sampling_version": SAMPLING_VERSION,
            "voting_version": VOTING_VERSION, "parser_version": PARSER_VERSION,
            "run_id": run_id, "settings": settings, "sources": {"trf": {"path": str(source)}},
            "status": "preview" if preview else "prepared"}


def _prepare(args, project_root, preview):
    validate_run_id(args.run_id)
    require(not args.helpfulness_run and args.reflection_rounds is None, "Multi-sample mode rejects Helpfulness/reflection options")
    require(args.variant in (None, "multi_sample") and args.scope in (None, "all"), "Multi-sample supports scope=all only")
    base = project_root / "output/trf_interaction"
    root = (base / ".previews" if preview else base) / args.run_id
    if args.resume:
        require(not preview, "Offline preview does not accept --resume")
        manifest, records, states = _load_run(root)
        require(manifest["run_id"] == args.run_id, "Run ID differs")
        require(not manifest.get("offline_reaggregation"), "Offline reaggregation cannot resume sampling")
        settings = manifest["settings"]
        for key, saved in (("samples", settings["samples"]), ("limit", settings["limit"]),
                           ("iou_threshold", settings["iou_threshold"]),
                           ("model", settings["model"]["name"]), ("max_tokens", settings["generation"]["max_tokens"]),
                           ("temperature", settings["generation"]["temperature"])):
            require(getattr(args, key) is None or getattr(args, key) == saved, f"Resume {key} conflicts")
        require(args.trf_run is None or str(resolve_project_path(project_root, args.trf_run).resolve()) ==
                manifest["sources"]["trf"]["path"], "Resume source path conflicts")
        return root, manifest, records, states
    if root.exists():
        raise FileExistsError(f"Run ID already exists: {root}. Use --resume or a new run-id.")
    require(args.trf_run is not None, "New runs require --trf-run")
    source = resolve_project_path(project_root, args.trf_run).resolve()
    inherited = load_json(source / "manifest.json")["compatibility"]
    model, generation = deepcopy(inherited["model"]), deepcopy(inherited["generation"])
    generation["temperature"] = 0.7 if args.temperature is None else args.temperature
    if args.model is not None:
        model["name"] = args.model
    if args.max_tokens is not None:
        generation["max_tokens"] = args.max_tokens
    count = 5 if args.samples is None else args.samples
    iou_threshold = DEFAULT_IOU_THRESHOLD if args.iou_threshold is None else args.iou_threshold
    settings = {"variant": "multi_sample", "scope": "all", "limit": args.limit, "samples": count,
                "model": model, "generation": generation, "iou_threshold": iou_threshold,
                "voting": voting_configuration(count, iou_threshold)}
    _validate_settings(settings, VOTING_VERSION)
    records = _source_inputs(source, args.limit)
    states = _empty_checkpoints(records, count)
    manifest = _new_manifest(args.run_id, settings, source, preview=preview)
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "input_snapshot.json", {"records": records})
    _save_checkpoints(root, states)
    atomic_write_json(root / "manifest.json", manifest)
    return root, manifest, records, states


def _finish(root, manifest, states, outputs):
    failed = any(row["status"] != "complete" for rows in states.values() for row in rows)
    failed = failed or any(pair[1]["status"] != "complete" for pair in outputs.values())
    manifest["status"] = "completed_with_errors" if failed else "completed"
    atomic_write_json(root / "manifest.json", manifest)
    return {"run_root": str(root), "status": manifest["status"], "has_errors": failed}


def run(args, *, project_root: Path, client_factory=None, progress=None, preview=False):
    root, manifest, records, states = _prepare(args, project_root, preview)
    settings = manifest["settings"]
    outputs = {r["idx"]: _project(r, states[r["idx"]], manifest) for r in records}
    _save_checkpoints(root, states)
    _write_outputs(root, outputs)
    if preview:
        return {"preview_root": str(root), "status": "preview"}
    pending = [r for r in records if any(s["status"] != "complete" for s in states[r["idx"]])]
    if pending:
        api_key, base_url = require_credentials()
        client = create_client(api_key=api_key, base_url=base_url, model=settings["model"],
                               generation=settings["generation"], client_factory=client_factory)
        manifest["status"] = "running"
        atomic_write_json(root / "manifest.json", manifest)
        for record in pending:
            idx = record["idx"]
            outputs[idx] = ({"idx": idx, "sentence": record["sentence"], "prediction": None},
                            {"idx": idx, "status": "pending", "has_errors": False})
            _write_outputs(root, outputs)
            for position, sample in enumerate(states[idx]):
                if sample["status"] == "complete":
                    continue
                label = f"idx={idx} sample={sample['sample_id']}/{settings['samples']}"
                result = run_conversation(client, record, settings["generation"], secrets=[api_key],
                                          include_audit=False,
                                          on_stage=(lambda stage: progress(f"{label} {stage}")) if progress else None)
                states[idx][position] = {"idx": idx, "sample_id": sample["sample_id"], **result}
                _save_checkpoints(root, states)
            outputs[idx] = _project(record, states[idx], manifest)
            _write_outputs(root, outputs)
    return _finish(root, manifest, states, outputs)


def reaggregate(args, *, project_root: Path, progress=None, preview=False):
    require(not preview and not args.resume, "Reaggregation does not accept preview or resume")
    require(args.variant in (None, "multi_sample") and all(getattr(args, key) is None for key in (
        "trf_run", "helpfulness_run", "scope", "limit", "model", "max_tokens", "reflection_rounds", "samples", "temperature", "iou_threshold")),
        "Reaggregation cannot change sampling options")
    validate_run_id(args.run_id)
    source = resolve_project_path(project_root, args.reaggregate_from).resolve()
    root = project_root / "output/trf_interaction" / args.run_id
    if root.exists():
        raise FileExistsError(f"Run ID already exists: {root}. Use a new run-id.")
    old, records, states = _load_run(source)
    require(all(s["status"] != "pending" for rows in states.values() for s in rows),
            "Reaggregation requires all sample slots to have been attempted")
    settings = deepcopy(old["settings"])
    settings["voting"] = voting_configuration(settings["samples"], settings["iou_threshold"])
    manifest = _new_manifest(args.run_id, settings, old["sources"]["trf"]["path"])
    manifest["offline_reaggregation"] = True
    manifest["reaggregation_source"] = str(source)
    outputs = {r["idx"]: _project(r, states[r["idx"]], manifest) for r in records}
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "input_snapshot.json", {"records": records})
    _save_checkpoints(root, states)
    _write_outputs(root, outputs)
    if progress:
        progress(f"Offline reaggregation finished; output={root}")
    return _finish(root, manifest, states, outputs)

