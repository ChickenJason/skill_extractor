"""Shared checkpoint, sampling, and reaggregation lifecycle."""

from common.io_utils import atomic_write_json, atomic_write_jsonl, read_jsonl
from common.qwen_runtime import resolve_provider


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def empty_checkpoints(records, count):
    return {record["idx"]: [
        {"idx": record["idx"], "sample_id": number, "status": "pending",
         "prediction": None, "error": None}
        for number in range(1, count + 1)
    ] for record in records}


def load_checkpoints(root, records, count, *, group, validated_prediction):
    states = empty_checkpoints(records, count)
    by_id = {record["idx"]: record for record in records}
    path = root / group / "checkpoints.jsonl"
    _require(path.is_file(), "Missing sampling checkpoints")
    seen = set()
    for row in read_jsonl(path):
        idx, number = row.get("idx"), row.get("sample_id")
        _require(type(idx) is int and idx in states and type(number) is int
                 and 1 <= number <= count, "Invalid checkpoint idx/sample_id")
        _require((idx, number) not in seen, "Duplicate sampling checkpoint")
        seen.add((idx, number))
        status = row.get("status")
        _require(status in ("complete", "request_error", "format_error", "pending"),
                 "Invalid checkpoint status")
        prediction = row.get("prediction")
        if status == "complete":
            prediction = validated_prediction(prediction, by_id[idx]["sentence"], idx)
            _require(prediction is not None, "Invalid saved sample prediction")
        else:
            _require(prediction is None, "Unsuccessful sample has a prediction")
        error = row.get("error")
        error = {key: error[key] for key in ("stage", "type", "message")
                 if key in error} if isinstance(error, dict) else None
        states[idx][number - 1] = {
            "idx": idx, "sample_id": number, "status": status,
            "prediction": prediction, "error": error if status.endswith("_error") else None,
        }
    _require(len(seen) == len(records) * count, "Missing sampling checkpoint slots")
    return states


def save_checkpoints(root, states, *, group):
    atomic_write_jsonl(root / group / "checkpoints.jsonl",
                       (row for rows in states.values() for row in rows))


def project(record, rows, manifest, *, vote_samples):
    pending = any(row["status"] == "pending" for row in rows)
    prediction = None
    if not pending:
        prediction = vote_samples(
            rows, manifest["settings"]["samples"], sentence=record["sentence"], idx=record["idx"],
            baseline=(record["baseline_prediction"]
                      if record["baseline_status"] == "complete" else None),
            configuration=manifest["settings"]["voting"],
        )
    status = "pending" if pending else "complete" if prediction is not None else "technical_error"
    return (
        {"idx": record["idx"], "sentence": record["sentence"], "prediction": prediction},
        {"idx": record["idx"], "status": status,
         "has_errors": any(row["status"] in ("request_error", "format_error") for row in rows)},
    )


def write_outputs(root, outputs, *, group):
    atomic_write_jsonl(root / group / "predictions.jsonl", (pair[0] for pair in outputs.values()))
    atomic_write_jsonl(root / group / "statuses.jsonl", (pair[1] for pair in outputs.values()))


def finish(root, manifest, states, outputs):
    failed = any(row["status"] != "complete" for rows in states.values() for row in rows)
    failed = failed or any(pair[1]["status"] != "complete" for pair in outputs.values())
    manifest["status"] = "completed_with_errors" if failed else "completed"
    atomic_write_json(root / "manifest.json", manifest)
    return {"run_root": str(root), "status": manifest["status"], "has_errors": failed}


def execute_sampling(module, root, manifest, records, states, *, preview, client_factory,
                     progress, save_checkpoints_at_start):
    settings = manifest["settings"]
    outputs = {record["idx"]: module._project(record, states[record["idx"]], manifest)
               for record in records}
    if save_checkpoints_at_start:
        module._save_checkpoints(root, states)
    module._write_outputs(root, outputs)
    if preview:
        return {"preview_root": str(root), "status": "preview"}
    pending = [record for record in records
               if any(row["status"] != "complete" for row in states[record["idx"]])]
    report_progress = getattr(module, "REPORT_SAMPLING_PROGRESS", False)
    if progress and report_progress:
        progress(f"Helpfulness sampling: queries={len(records)}, pending={len(pending)}, "
                 f"samples={settings['samples']}; output={root}")
    if pending:
        client_model = {**settings["model"], "provider": resolve_provider(settings["model"], manifest)}
        api_key, base_url = module.require_credentials(client_model)
        client = module.create_client(api_key=api_key, base_url=base_url, model=client_model,
                                      generation=settings["generation"], client_factory=client_factory)
        manifest["status"] = "running"
        atomic_write_json(root / "manifest.json", manifest)
        for record in pending:
            idx = record["idx"]
            outputs[idx] = (
                {"idx": idx, "sentence": record["sentence"], "prediction": None},
                {"idx": idx, "status": "pending", "has_errors": False},
            )
            module._write_outputs(root, outputs)
            for position, sample in enumerate(states[idx]):
                if sample["status"] == "complete":
                    continue
                label = f"idx={idx} sample={sample['sample_id']}/{settings['samples']}"
                result = module.run_conversation(
                    client, record, settings["generation"], secrets=[api_key], include_audit=False,
                    on_stage=(lambda stage: progress(f"{label} {stage}")) if progress else None,
                )
                states[idx][position] = {"idx": idx, "sample_id": sample["sample_id"], **result}
                module._save_checkpoints(root, states)
                if progress and report_progress:
                    progress(f"{label} status={result['status']}")
            outputs[idx] = module._project(record, states[idx], manifest)
            module._write_outputs(root, outputs)
    result = module._finish(root, manifest, states, outputs)
    if progress and report_progress:
        progress(f"Helpfulness sampling finished: {result['status']}; output={root}")
    return result


def write_reaggregated_run(module, root, manifest, records, states, *, progress=None):
    outputs = {record["idx"]: module._project(record, states[record["idx"]], manifest)
               for record in records}
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "input_snapshot.json", {"records": records})
    module._save_checkpoints(root, states)
    module._write_outputs(root, outputs)
    if progress:
        progress(f"Offline reaggregation finished; output={root}")
    return module._finish(root, manifest, states, outputs)
