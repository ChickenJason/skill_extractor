"""Shared checkpoint, sampling, and reaggregation lifecycle."""

from collections import Counter
from dataclasses import dataclass
from functools import partial

from common.consensus import Sample, aggregate_consensus, canonical_prediction
from common.checkpoint_log import CheckpointLog, UPDATES, replay_updates
from common.concurrent_executor import Conversation, Performance, execute_conversations
from common.failed_responses import FailedResponses
from common.initial_assessment import SharedAdjudication, validate_initial_evidence
from common.io_utils import atomic_write_json, atomic_write_jsonl, indexed, read_jsonl, require, sha256_json
from common.provenance import validate_prompt
from common.qwen_runtime import create_client
from common.run_contract import (
    STAGES, baseline_prompts, bind_checkpoint, check_identity, checked_checkpoint,
    published_result, track_progress,
)
from common.sampling_fallback import checked_baseline, final_answer

GROUP = "multi_sample_all"


def sampling_inputs(source, manifest):
    """Join the complete source. Branches validate all records before selecting a prefix."""
    predictions = published_result(source, manifest, "predictions.jsonl")
    statuses = published_result(source, manifest, "statuses.jsonl")
    snapshot = baseline_prompts(source, manifest)
    prompts = indexed(snapshot, "Baseline prompts")
    require(bool(prompts), "Empty sampling source")
    require(prompts.keys() == predictions.keys() == statuses.keys(), "Baseline source indices differ")
    for idx in sorted(prompts):
        query, saved = predictions[idx], prompts[idx]
        sentence = saved.get("sentence")
        require(sentence == query.get("sentence"), f"Prompt sentence differs idx={idx}")
        require("prediction" in query, f"Missing baseline prediction field idx={idx}")
        baseline = statuses[idx]
        if baseline.get("status") == "skipped_abstained":
            require(query["prediction"] is None and saved["query_decision"]["status"] == "abstained",
                    f"Invalid skipped target idx={idx}")
            continue
        require(baseline.get("sentence", sentence) == sentence
                and ((baseline.get("status") in ("complete", "pending") and baseline.get("error") is None)
                     or (baseline.get("status") in ("request_error", "format_error")
                         and isinstance(baseline.get("error"), dict))),
                f"Baseline status differs idx={idx}")
        yield {"idx": idx, "sentence": sentence, "prompts": saved.get("prompts"),
               "query_decision": saved["query_decision"],
               **({"updated_annotation": saved["updated_annotation"]} if "updated_annotation" in saved else {}),
               "baseline_status": baseline["status"], "baseline_prediction": query["prediction"],
               "retrieval": saved.get("retrieval")}, saved


def validate_inputs(records, branch):
    by_idx = indexed(records, "Sampling inputs")
    for idx, record in by_idx.items():
        sentence = record.get("sentence")
        require(isinstance(sentence, str) and sentence.strip(), f"Missing target sentence idx={idx}")
        checked_baseline(record)
        validate_prompt(record, branch)
        validate_initial_evidence(record)
    return [by_idx[idx] for idx in sorted(by_idx)]


def empty_checkpoints(records, count):
    return {record["idx"]: [
        {"idx": record["idx"], "sample_id": number, "status": "pending",
         "prediction": None, "error": None, "round_id": 0}
        for number in range(1, count + 1)
    ] for record in records}


def _progress(states):
    for rows in states.values():
        for row in rows:
            yield 2 if row["status"] == "complete" else int(row["status"] != "pending")


def check_slot(row, record, count, *, pending=False):
    idx = record["idx"]
    require(set(row) == {"idx", "sample_id", "status", "prediction", "error", "round_id"},
            "Invalid sampling checkpoint fields")
    number, epoch = row["sample_id"], row["round_id"]
    require(type(row["idx"]) is int and row["idx"] == idx and type(number) is int
            and 1 <= number <= count and type(epoch) is int and epoch >= 0,
            "Invalid checkpoint idx/sample_id")
    status, prediction, error = row["status"], row["prediction"], row["error"]
    require((status == "pending" and pending and epoch == 0)
            or (status in ("complete", "request_error", "format_error") and epoch > 0),
            "Invalid sampling checkpoint status")
    if status == "complete":
        canonical_prediction(record["sentence"], prediction)
    else:
        require(prediction is None, "Unsuccessful sample has a prediction")
    if status.endswith("_error"):
        require(isinstance(error, dict) and set(error) == {"stage", "type", "message"}
                and error["stage"] in STAGES and isinstance(error["type"], str)
                and isinstance(error["message"], str), "Invalid sampling checkpoint error")
    else:
        require(error is None, "Unexpected sampling checkpoint error")


def load_checkpoints(root, records, manifest):
    identity = check_identity(manifest)
    count = manifest["settings"]["samples"]
    states = empty_checkpoints(records, count)
    by_id = {record["idx"]: record for record in records}
    path = root / GROUP / "checkpoints.jsonl"
    require(path.is_file(), "Missing sampling checkpoints")

    def validate(row):
        checked_checkpoint(row, identity, GROUP)
        idx = row.get("idx")
        require(type(idx) is int and idx in by_id, "Invalid checkpoint idx")
        check_slot(row, by_id[idx], count, pending=True)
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
        require(slot["round_id"] == manifest["round"]["id"] and
                (previous == slot or (previous["status"] != "complete" and
                                      previous["round_id"] < slot["round_id"])),
                "Invalid checkpoint progress: cannot overwrite a successful sample or conflicting update")
        states[idx][number - 1] = slot

    replay_updates(root, apply)
    verify_round(manifest, states)
    track_progress(manifest, GROUP, _progress(states), restoring=True)
    return states


def save_checkpoints(root, states, manifest):
    track_progress(manifest, GROUP, _progress(states))
    atomic_write_jsonl(root / GROUP / "checkpoints.jsonl",
                       (bind_checkpoint(row, manifest["config_sha256"], GROUP)
                        for rows in states.values() for row in rows))


def compact_updates(root, states, manifest):
    # Only discard the log once the complete slot table is durable.
    path = root / UPDATES
    if path.exists():
        save_checkpoints(root, states, manifest)
        path.unlink()


def start_round(manifest, tasks):
    plan = {"id": manifest.get("round", {}).get("id", 0) + 1,
            "targets": [[t.record["idx"], t.sample_id] for t in tasks]}
    manifest["round"] = plan
    manifest["round_sha256"] = sha256_json([manifest["config_sha256"], plan])


def verify_round(manifest, states, *, finished=False):
    plan = manifest.get("round")
    require(isinstance(plan, dict) and type(plan.get("id")) is int and plan["id"] >= 0
            and manifest.get("round_sha256") == sha256_json([manifest["config_sha256"], plan]),
            "Invalid sampling round progress")
    targets = plan["targets"]
    require(isinstance(targets, list) and all(isinstance(t, list) and len(t) == 2
            and all(type(n) is int for n in t) and t[0] in states
            and 1 <= t[1] <= len(states[t[0]]) for t in targets),
            "Invalid sampling round targets")
    keys = {tuple(k) for k in targets}
    require(len(keys) == len(targets), "Duplicate sampling round targets")
    for idx, rows in states.items():
        for row in rows:
            target = (idx, row["sample_id"]) in keys
            epoch = row["round_id"]
            require(epoch <= plan["id"] and (not epoch or epoch < plan["id"] or target),
                    "Foreign sampling round")
            if plan["id"]:
                require(target == (epoch == plan["id"] or row["status"] != "complete"),
                        "Sampling round targets differ from checkpoint progress")
            if finished:
                require(row["status"] != "pending" and (not target or epoch == plan["id"]),
                        "Reaggregation requires all sample slots to have been attempted this round")


def project(record, rows, manifest):
    idx, sentence = record["idx"], record["sentence"]
    settings = manifest["settings"]
    count = settings["samples"]
    require(len(rows) == count, "Missing sampling slots")
    for number, row in enumerate(rows, 1):
        check_slot(row, record, count)
        require(row["sample_id"] == number, "Duplicate or misplaced sample")
    result = aggregate_consensus(
        idx=idx, sentence=sentence, total_samples=count, config=settings["aggregation"],
        samples=[Sample(row["sample_id"]-1, row["prediction"],
                        None if row["status"] == "complete" else row["status"]) for row in rows],
    )
    prediction, audit = final_answer(record, rows, result)
    return ({"idx": idx, "sentence": sentence, "prediction": prediction},
            {"idx": idx, "status": audit["final_status"], "has_errors": audit["invalid_votes"] > 0},
            audit)


OUTPUTS = ("predictions.jsonl", "statuses.jsonl", "voting_audit.jsonl")


@dataclass(frozen=True)
class VerifiedResults:
    """Results recomputed from checkpoints under the current source lock."""
    outputs: dict[int, tuple[dict, dict, dict]]
    summary: dict
    digests: dict[str, str]
    missing: tuple[str, ...]


def output_files(outputs):
    indexes = sorted(outputs)
    return {f"{GROUP}/{name}": [outputs[idx][i] for idx in indexes]
            for i, name in enumerate(OUTPUTS)}


def output_digests(files):
    return {name: sha256_json(rows) for name, rows in files.items()}


def write_outputs(root, files):
    for name, rows in files.items():
        atomic_write_jsonl(root / name, rows)


def validate_sampling_audit(idx, state, audit, samples):
    """Check one published status and vote audit without needing the parent checkpoints."""
    status = state["status"]
    valid, invalid = audit.get("valid_votes"), audit.get("invalid_votes")
    consensus = audit.get("consensus_status")
    require(type(valid) is int and type(invalid) is int and min(valid, invalid) >= 0
            and valid + invalid == samples and state.get("has_errors") is (invalid > 0)
            and all(type(audit.get(key)) is int and audit[key] >= 0
                    for key in ("no_skill_votes", "has_skill_votes"))
            and audit["no_skill_votes"] + audit["has_skill_votes"] == valid
            and consensus in ("accepted", "negative", "unsolved", "abstained")
            and audit.get("final_status") == status and "final_source" in audit
            and type(audit.get("baseline_eligible")) is bool and "no_prediction_reason" in audit,
            f"Inconsistent sampling audit idx={idx}")
    source = audit["final_source"]
    if status == "technical_error":
        require(source is None and valid == 0 and not audit["baseline_eligible"]
                and consensus == "abstained" and audit.get("fallback_used") is False
                and audit["no_prediction_reason"] == "no_valid_sample_or_baseline",
                f"Invalid sampling technical_error idx={idx}")
    else:
        expected = ("baseline" if not valid else
                    "consensus" if consensus in ("accepted", "negative") else "answer_vote")
        require(status == "complete" and source == expected and audit["no_prediction_reason"] is None
                and (valid or audit["baseline_eligible"])
                and audit.get("fallback_used") is (source != "consensus"),
                f"Invalid sampling source idx={idx}")
    return source


def summary(outputs, states, manifest, records):
    verify_round(manifest, states, finished=True)
    settings = manifest["settings"]
    count, n = settings["selected_count"], settings["samples"]
    selected = indexed(records, "Selected sampling inputs")
    require(len(outputs) == count and outputs.keys() == states.keys() == selected.keys()
            and sha256_json(sorted(outputs)) == settings["selected_indexes_sha256"],
            "Sampling output indices differ")
    sources, original, failures, empty = Counter(), Counter(), Counter(), Counter()
    missing = []
    for idx, (record, status, audit) in outputs.items():
        source = validate_sampling_audit(idx, status, audit, n)
        pred = record["prediction"]
        invalid = sum(r["status"] != "complete" for r in states[idx])
        baseline = checked_baseline(selected[idx])
        require(record["sentence"] == selected[idx]["sentence"]
                and all(type(row["idx"]) is int and row["idx"] == idx for row in (record, status, audit))
                and len(states[idx]) == n and audit["baseline_eligible"] is (baseline is not None)
                and audit["invalid_votes"] == invalid,
                "Sampling vote/status mismatch")
        original[audit["consensus_status"]] += 1
        failures.update(r["status"] for r in states[idx] if r["status"] != "complete")
        if pred is None:
            require(source is None, "Invalid technical_error result")
            missing.append(idx)
        else:
            require(source is not None and (source != "baseline" or pred == baseline),
                    "Invalid sampling source")
            sources[source] += 1
            if not canonical_prediction(record["sentence"], pred)["spans"]:
                empty[source] += 1
    audits = [row[2] for row in outputs.values()]
    complete = sum(sources.values())
    return dict(selected_count=count, complete_count=complete, technical_error_count=len(missing),
                pending_count=0, uncovered_indexes=sorted(missing), prediction_coverage=complete/count if count else None,
                consensus_statuses=dict(original), final_sources=dict(sources),
                empty_predictions=dict(empty), failures=dict(failures),
                sentences_with_errors=sum(row[1]["has_errors"] for row in outputs.values()),
                weighting_applied=sum(a["weighting_applied"] for a in audits),
                positive_to_negative=sum(a["positive_to_negative"] for a in audits),
                lost_locked_sentences=sum(a["lost_locked_span_count"] > 0 for a in audits),
                lost_locked_spans=sum(a["lost_locked_span_count"] for a in audits))


def completed_result(root, manifest):
    return {"run_root": str(root), "status": manifest["status"],
            "has_errors": manifest["status"] == "completed_with_errors", "summary": manifest["summary"]}


def finish(root, manifest):
    require(manifest["summary"]["pending_count"] == 0, "Sampling tasks are still pending")
    for name in OUTPUTS:
        published_result(root, manifest, f"{GROUP}/{name}")
    failed = bool(manifest["summary"]["sentences_with_errors"])
    manifest["status"] = "completed_with_errors" if failed else "completed"
    atomic_write_json(root / "manifest.json", manifest)
    return completed_result(root, manifest)


def execute_sampling(branch, root, manifest, records, states, *, verified, preview, client_factory,
                     progress, workers=1):
    settings = manifest["settings"]
    tasks = [
        Conversation(record, row["sample_id"])
        for record in records for row in states[record["idx"]]
        if row["status"] != "complete"
    ]
    if verified and not tasks:
        if not verified.missing and not (root / UPDATES).exists():
            if progress:
                progress(f"{branch.label} sampling already complete; output={root}")
            return completed_result(root, manifest)
        # Only repair missing files, retaining the original verified digests.
        manifest["status"] = "running"
        atomic_write_json(root / "manifest.json", manifest)
        compact_updates(root, states, manifest)
        if verified.missing:
            files = output_files(verified.outputs)
            write_outputs(root, {name: files[name] for name in verified.missing})
        return finish(root, manifest)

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
                {"idx": idx, "final_status": "pending", "final_source": None},
            )
        elif verified:
            outputs[idx] = verified.outputs[idx]
        else:
            outputs[idx] = project(record, states[idx], manifest)

    def publish():
        pending = sum(bool(n) for n in remaining.values())
        if pending:
            manifest["summary"] = {"selected_count": len(records), "pending_count": pending}
        else:
            manifest["summary"] = summary(outputs, states, manifest, records)
        # Bind all three ordered columns before the writer sees any of the rows.
        files = output_files(outputs)
        manifest["results_sha256"] = output_digests(files)
        write_outputs(root, files)

    if not preview and not tasks and manifest["status"] != "running":
        manifest["status"] = "running"
        atomic_write_json(root / "manifest.json", manifest)
    if preview or not tasks:
        compact_updates(root, states, manifest)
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
        manifest["provider"]["base_url"] = base_url

        def new_client():
            return create_client(
                api_key=api_key, base_url=base_url, model=client_model,
                generation=settings["generation"], client_factory=client_factory,
            )

        log = CheckpointLog(root)
        failures = FailedResponses(root, manifest)
        performance = Performance(workers)
        compact_updates(root, states, manifest)
        start_round(manifest, tasks)
        manifest["status"] = "running"
        manifest["summary"] = {"selected_count": len(records), "pending_count": len(remaining)}
        manifest["performance"] = {**performance.snapshot(), **log.metrics()}
        # A resume without credentials must not hide previously published votes.
        atomic_write_json(root / "manifest.json", manifest)
        publish()

        def commit(task, result):
            idx, number = task.record["idx"], task.sample_id
            require(type(idx) is int and idx in states and type(number) is int and
                    1 <= number <= settings["samples"] and states[idx][number-1]["status"] != "complete"
                    and states[idx][number-1]["round_id"] < manifest["round"]["id"]
                    and isinstance(result, dict) and all(
                        type(result.get(k, v)) is int and result.get(k, v) == v
                        for k, v in (("idx", idx), ("sample_id", number))),
                    "Sampling task differs")
            slot = {"idx": idx, "sample_id": number, "status": result["status"],
                    "prediction": result["prediction"], "error": result["error"],
                    "round_id": manifest["round"]["id"]}
            check_slot(slot, task.record, settings["samples"])
            failures.record(GROUP, task.record, result, sample_id=number)
            with log.commit(bind_checkpoint(slot, manifest["config_sha256"], GROUP)):
                states[idx][number - 1] = slot
                remaining[idx] -= 1
                if remaining[idx] == 0:
                    outputs[idx] = project(task.record, states[idx], manifest)

        def compact(*, interrupted):
            manifest["performance"] = {**performance.snapshot(), **log.metrics()}
            compact_updates(root, states, manifest)
            publish()
            if interrupted:
                atomic_write_json(root / "manifest.json", manifest)

        with log.compact_on_exit(compact):
            adjudication = SharedAdjudication(root.parent.parent / "shared_stage1", manifest, {})
            execute_conversations(
                tasks, create_client=new_client,
                run_conversation=partial(branch.run_conversation, initial=adjudication),
                generation=settings["generation"], secrets=[api_key], progress=progress,
                performance=performance, commit=commit,
            )
    result = finish(root, manifest)
    if progress:
        progress(f"{branch.label} sampling finished: {result['status']}; output={root}")
    return result


def write_reaggregated_run(root, manifest, records, states, *, verified, verify_source, progress=None):
    if verified:
        # The same inputs and slots were checked under the source identity. The
        # derived run has its own identity, round digest and checkpoint bindings.
        verify_round(manifest, states, finished=True)
        outputs = verified.outputs
        manifest["summary"] = verified.summary
    else:
        outputs = {r["idx"]: project(r, states[r["idx"]], manifest) for r in records}
        manifest["summary"] = summary(outputs, states, manifest, records)
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "input_snapshot.json", {"records": records})
    save_checkpoints(root, states, manifest)
    files = output_files(outputs)
    manifest["results_sha256"] = verified.digests if verified else output_digests(files)
    write_outputs(root, files)
    verify_source()
    result = finish(root, manifest)
    if progress:
        progress(f"Offline reaggregation finished; output={root}")
    return result
