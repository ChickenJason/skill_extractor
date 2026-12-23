"""Shared checkpoint, sampling, and reaggregation lifecycle."""

from collections import Counter

from common.checkpoint_log import CheckpointLog, UPDATES, replay_updates
from common.concurrent_executor import Conversation, Performance, execute_conversations
from common.failed_responses import FailedResponses
from common.io_utils import atomic_write_json, atomic_write_jsonl, indexed, read_jsonl, require
from common.qwen_runtime import create_client
from common.run_contract import (
    STAGES, baseline_prompts, bind_checkpoint, check_identity, checked_checkpoint,
    publish_result, published_result, track_progress,
)

GROUP = "multi_sample_all"


def sampling_inputs(source, limit, manifest):
    """Read verified baseline files once. Each branch keeps only its own evidence."""
    predictions = published_result(source, manifest, "predictions.jsonl")
    statuses = published_result(source, manifest, "statuses.jsonl")
    snapshot = baseline_prompts(source, manifest)
    prompts = indexed(snapshot, "Baseline prompts")
    for idx in sorted(predictions)[:limit]:
        require(idx in prompts and idx in statuses, f"Missing baseline source record idx={idx}")
        query, saved = predictions[idx], prompts[idx]
        require(saved.get("sentence") == query.get("sentence"), f"Prompt sentence differs idx={idx}")
        require("prediction" in query, f"Missing baseline prediction field idx={idx}")
        evidence = saved.get("retrieval")
        require(isinstance(evidence, dict) and isinstance(evidence.get("demonstrations"), list),
                f"Missing baseline examples idx={idx}")
        record = {"idx": idx, "sentence": query.get("sentence"), "prompts": saved.get("prompts"),
                  "baseline_status": statuses[idx].get("status"), "baseline_prediction": query["prediction"]}
        yield record, saved, evidence["demonstrations"]


def validate_inputs(records):
    by_idx = indexed(records, "Sampling inputs")
    require(bool(by_idx), "Empty sampling inputs")
    for idx, record in by_idx.items():
        sentence, prompts = record.get("sentence"), record.get("prompts")
        require(isinstance(sentence, str) and sentence.strip(), f"Missing target sentence idx={idx}")
        require(isinstance(prompts, dict) and all(
            isinstance(prompts.get(stage), str) and prompts[stage].strip() for stage in STAGES
        ), f"Missing original three-stage prompts idx={idx}")
        require(record.get("baseline_status") in ("complete", "pending", "request_error", "format_error")
                and "baseline_prediction" in record, f"Invalid baseline state idx={idx}")
    return [by_idx[idx] for idx in sorted(by_idx)]


def empty_checkpoints(records, count):
    return {record["idx"]: [
        {"idx": record["idx"], "sample_id": number, "status": "pending",
         "prediction": None, "error": None}
        for number in range(1, count + 1)
    ] for record in records}


def _progress(states):
    for rows in states.values():
        for row in rows:
            yield 2 if row["status"] == "complete" else int(row["status"] != "pending")


def load_checkpoints(root, records, manifest, *, validated_prediction):
    identity = check_identity(manifest)
    count = manifest["settings"]["samples"]
    states = empty_checkpoints(records, count)
    by_id = {record["idx"]: record for record in records}
    path = root / GROUP / "checkpoints.jsonl"
    require(path.is_file(), "Missing sampling checkpoints")

    def validate(row):
        checked_checkpoint(row, identity, GROUP)
        require(set(row) == {"idx", "sample_id", "status", "prediction", "error"},
                "Invalid sampling checkpoint fields")
        idx, number = row["idx"], row["sample_id"]
        require(type(idx) is int and idx in states and type(number) is int
                and 1 <= number <= count, "Invalid checkpoint idx/sample_id")
        status, prediction, error = row["status"], row["prediction"], row["error"]
        require(status in ("complete", "request_error", "format_error", "pending"),
                "Invalid checkpoint status")
        if status == "complete":
            validated = validated_prediction(prediction, by_id[idx]["sentence"], idx)
            require(validated is not None and prediction == validated, "Invalid saved sample prediction")
        else:
            require(prediction is None, "Unsuccessful sample has a prediction")
        if status.endswith("_error"):
            require(isinstance(error, dict) and set(error) == {"stage", "type", "message"}
                    and error["stage"] in ("stage1", "stage2", "stage3")
                    and isinstance(error["type"], str) and isinstance(error["message"], str),
                    "Invalid sampling checkpoint error")
        else:
            require(error is None, "Unexpected sampling checkpoint error")
        return row

    seen = set()
    for row in read_jsonl(path):
        slot = validate(row)
        idx, number = slot["idx"], slot["sample_id"]
        require((idx, number) not in seen, "Duplicate sampling checkpoint")
        seen.add((idx, number))
        states[idx][number - 1] = slot
    require(len(seen) == len(records) * count, "Missing sampling checkpoint slots")

    # Each slot is attempted at most once between compactions. Offline re-voting
    # can use this same view without ever modifying the source run.
    seen.clear()

    def apply(row):
        slot = validate(row)
        idx, number = slot["idx"], slot["sample_id"]
        require(slot["status"] != "pending", "Invalid sample update")
        require((idx, number) not in seen, "Duplicate sample update")
        seen.add((idx, number))
        previous = states[idx][number - 1]
        require(previous["status"] != "complete" or previous == slot,
                "Cannot overwrite a successful sample")
        states[idx][number - 1] = slot

    replay_updates(root, apply)
    track_progress(manifest, GROUP, _progress(states), restoring=True)
    return states


def save_checkpoints(root, states, manifest):
    track_progress(manifest, GROUP, _progress(states))
    atomic_write_jsonl(root / GROUP / "checkpoints.jsonl",
                       (bind_checkpoint(row, manifest["config_sha256"], GROUP)
                        for rows in states.values() for row in rows))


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


def write_outputs(root, manifest, outputs):
    publish_result(root, manifest, f"{GROUP}/predictions.jsonl", (pair[0] for pair in outputs.values()))
    publish_result(root, manifest, f"{GROUP}/statuses.jsonl", (pair[1] for pair in outputs.values()))


def finish(root, manifest, states, outputs):
    failed = any(row["status"] != "complete" for rows in states.values() for row in rows)
    failed = failed or any(pair[1]["status"] != "complete" for pair in outputs.values())
    manifest["status"] = "completed_with_errors" if failed else "completed"
    atomic_write_json(root / "manifest.json", manifest)
    return {"run_root": str(root), "status": manifest["status"], "has_errors": failed}


def execute_sampling(branch, root, manifest, records, states, *, preview, client_factory,
                     progress, workers=1):
    settings = manifest["settings"]
    tasks = [
        Conversation(record, row["sample_id"])
        for record in records for row in states[record["idx"]]
        if row["status"] != "complete"
    ]
    # Error slots already have a status, but their retries still have to finish
    # before publishing the next vote. Keep checkpoints intact until replacement.
    remaining = Counter(task.record["idx"] for task in tasks)
    outputs = {}
    for record in records:
        idx = record["idx"]
        if remaining[idx]:
            outputs[idx] = (
                {"idx": idx, "sentence": record["sentence"], "prediction": None},
                {"idx": idx, "status": "pending", "has_errors": False},
            )
        else:
            outputs[idx] = project(record, states[idx], manifest, vote_samples=branch.vote_samples)

    def publish():
        # Only discard the log once the complete slot table is durable.
        if (root / UPDATES).exists():
            save_checkpoints(root, states, manifest)
            (root / UPDATES).unlink()
        write_outputs(root, manifest, outputs)

    if preview or not tasks:
        publish()
    if preview:
        atomic_write_json(root / "manifest.json", manifest)
        return {"preview_root": str(root), "status": "preview"}
    if progress:
        progress(f"{branch.label} sampling: queries={len(records)}, pending={len(remaining)}, "
                 f"samples={settings['samples']}; output={root}")
    if tasks:
        client_model = {**settings["model"], "provider": manifest["provider"]["resolved"]}
        api_key, base_url = branch.require_credentials(client_model)

        def new_client():
            return create_client(
                api_key=api_key, base_url=base_url, model=client_model,
                generation=settings["generation"], client_factory=client_factory,
            )

        log = CheckpointLog(root)
        failures = FailedResponses(root, manifest)
        performance = Performance(workers)
        manifest["status"] = "running"
        manifest["performance"] = {**performance.snapshot(), **log.metrics()}
        # A resume without credentials must not hide previously published votes.
        publish()
        atomic_write_json(root / "manifest.json", manifest)

        def commit(task, result):
            idx, number = task.record["idx"], task.sample_id
            failures.record(GROUP, task.record, result, sample_id=number)
            slot = {"idx": idx, "sample_id": number, "status": result["status"],
                    "prediction": result["prediction"], "error": result["error"]}
            with log.commit(bind_checkpoint(slot, manifest["config_sha256"], GROUP)):
                states[idx][number - 1] = slot
                remaining[idx] -= 1
                if remaining[idx] == 0:
                    outputs[idx] = project(task.record, states[idx], manifest, vote_samples=branch.vote_samples)

        def compact(*, interrupted):
            manifest["performance"] = {**performance.snapshot(), **log.metrics()}
            publish()
            if interrupted:
                atomic_write_json(root / "manifest.json", manifest)

        with log.compact_on_exit(compact):
            execute_conversations(
                tasks, create_client=new_client, run_conversation=branch.run_conversation,
                generation=settings["generation"], secrets=[api_key], progress=progress,
                performance=performance, commit=commit,
            )
    result = finish(root, manifest, states, outputs)
    if progress:
        progress(f"{branch.label} sampling finished: {result['status']}; output={root}")
    return result


def write_reaggregated_run(branch, root, manifest, records, states, *, progress=None):
    outputs = {record["idx"]: project(record, states[record["idx"]], manifest, vote_samples=branch.vote_samples)
               for record in records}
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "input_snapshot.json", {"records": records})
    save_checkpoints(root, states, manifest)
    write_outputs(root, manifest, outputs)
    if progress:
        progress(f"Offline reaggregation finished; output={root}")
    return finish(root, manifest, states, outputs)
