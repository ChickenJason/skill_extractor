"""Durably commit one reflection stage and its usage in the same ordered log."""

from common.checkpoint_log import UPDATES, replay_updates
from common.io_utils import atomic_write_json, atomic_write_jsonl, indexed, read_jsonl, require
from common.reflection_render import record_reflection_usage, valid_usage_counts
from common.run_contract import STAGES, bind_checkpoint, check_identity, checked_checkpoint, publish_result, track_progress


def _record_usage(manifest, event):
    usage = manifest.get("reflection_usage", manifest)
    record_reflection_usage(usage, event, event["usage"])
    if manifest["settings"]["scope"] == "both":
        usage["usage_requests"][-1]["group"] = event["group"]


def commit_stage(log, manifest, group, state, prompt, result):
    event = {"group": group, "idx": prompt["idx"], "round": prompt["round"],
             "stage": prompt["stage"], "status": result["status"]}
    if result["status"] == "complete":
        usage = manifest.get("reflection_usage", manifest)
        event.update(content=result["content"], usage=result["usage"],
                     usage_index=len(usage["usage_requests"]))
        if prompt["stage"] == "stage2":
            event["stage3_prompt"] = result["stage3_prompt"]
        if prompt["stage"] == "stage3" and prompt["round"] == state.rounds:
            event["prediction"] = result["prediction"]
    else:
        event["error"] = result["error"]
    with log.commit(bind_checkpoint(event, manifest["config_sha256"], group)):
        state.accept(result)
        if result["status"] == "complete":
            _record_usage(manifest, event)


def load_groups(root, manifest, records, groups):
    identity = check_identity(manifest)
    expected = indexed(records, "frozen reflection queries").keys()
    saved = {}
    for group in groups:
        path = root / group / "checkpoints.jsonl"
        require(path.is_file(), f"Missing reflection checkpoints: {group}")
        rows = indexed(read_jsonl(path), "reflection checkpoints")
        require(rows and rows.keys() == expected, "Reflection checkpoint queries differ from frozen inputs")
        saved[group] = {idx: checked_checkpoint(row, identity, group) for idx, row in rows.items()}
    replay_stages(root, manifest, saved)
    return saved


def replay_stages(root, manifest, saved):
    """Merge raw rows before constructing workspaces. Groups and usage may have
    reached different files when the previous compaction was interrupted.
    """
    requests = manifest.get("reflection_usage", manifest)["usage_requests"]
    rounds = manifest["settings"]["reflection_rounds"]
    positions = {}
    next_usage = None

    def apply(event):
        nonlocal next_usage
        checked_checkpoint(event, manifest["config_sha256"], event["group"])
        group, idx, number, stage = (event[k] for k in ("group", "idx", "round", "stage"))
        require(type(idx) is int and type(number) is int and 1 <= number <= rounds
                and stage in STAGES, "Invalid reflection position")
        row = saved[group][idx]
        position = (number - 1) * len(STAGES) + STAGES.index(stage)
        responses = row["responses"]
        key = (group, idx)
        require(position == positions.get(key, position) and position <= len(responses),
                "Out-of-order reflection stage")
        status = event["status"]
        if status != "complete":
            require(status in ("request_error", "format_error") and position == len(responses)
                    and row["status"] in ("pending", "request_error", "format_error"),
                    "Invalid failed stage")
            row.update(status=status, error=event["error"])
            positions[key] = None  # Failure ends this task until the next invocation.
            return

        positions[key] = position + 1
        content, usage, index = event["content"], event["usage"], event["usage_index"]
        require(isinstance(content, str) and valid_usage_counts(usage)
                and type(index) is int and 0 <= index <= len(requests)
                and (next_usage is None or index == next_usage), "Invalid stage content or usage")
        next_usage = index + 1
        final = position + 1 == len(STAGES) * rounds
        prediction = event["prediction"] if final else None
        if position < len(responses):
            # A group snapshot was already replaced. Still recover any missing usage.
            require(responses[position] == content and (not final or row["prediction"] == prediction)
                    and (stage != "stage2" or row["stage3_prompts"][number - 1] == event["stage3_prompt"]),
                    "Conflicting reflection checkpoint")
        else:
            require(row["status"] in ("pending", "request_error", "format_error"),
                    "Cannot overwrite a finished reflection")
            responses.append(content)
            if stage == "stage2":
                row["stage3_prompts"].append(event["stage3_prompt"])
            row.update(status="complete" if final else "pending", error=None, prediction=prediction)
        if index == len(requests):
            _record_usage(manifest, event)
        else:
            item = requests[index]
            require(all(item[k] == event[k] for k in ("idx", "round", "stage", "usage"))
                    and (manifest["settings"]["scope"] != "both" or item["group"] == group),
                    "Conflicting reflection usage")

    replay_updates(root, apply)


def publish_groups(root, groups, manifest, *, recovering=False):
    """Replace every snapshot and projection before retiring the shared log."""
    # Validate all groups before the first write, including partially compacted runs.
    for group, states in groups.items():
        positions = (2 * len(s.responses) + int(s.error is not None) for s in states.values())
        track_progress(manifest, group, positions, restoring=recovering)
    # On a clean resume only the projections may need repair.
    save = not recovering or (root / UPDATES).exists()
    for group, states in groups.items():
        directory = root / group
        if save:
            atomic_write_jsonl(directory / "checkpoints.jsonl", (
                bind_checkpoint(s.checkpoint(), manifest["config_sha256"], group) for s in states.values()))
        publish_result(root, manifest, f"{group}/predictions.jsonl", (
            {"idx": s.record["idx"], "sentence": s.record["sentence"], "prediction": s.prediction}
            for s in states.values()))
        publish_result(root, manifest, f"{group}/statuses.jsonl", (
            {"idx": s.record["idx"], "status": s.status, "error": s.error}
            for s in states.values()))
    if save:
        atomic_write_json(root / "manifest.json", manifest)
        (root / UPDATES).unlink(missing_ok=True)
