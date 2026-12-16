"""Persist Fusion attempts in completion order and recover them in sentence order."""

from common.checkpoint_log import UPDATES, replay_updates
from common.io_utils import atomic_write_jsonl, require, required_jsonl
from common.reflection_render import valid_usage_counts
from common.run_contract import bind_checkpoint, checked_checkpoint
from common.skill_spans import canonical_prediction, parse_stage3_with_annotation
from fusion_agent.aggregation import has_prediction

RETRYABLE = ("request_error", "format_error")
READY = ("pending", *RETRYABLE)


def initial_state(record):
    status = "pending" if has_prediction(record) else "skipped_source_invalid"
    return {"idx": record["idx"], "status": status, "prediction": None, "attempts": []}


def _validate_attempt(record, attempt, prediction):
    idx = record["idx"]
    fields = {"status", "content", "error", "usage"}
    require(isinstance(attempt, dict), f"Invalid attempt idx={idx}")
    complete = attempt.get("status") == "complete"
    if complete:
        fields.add("reconstruction")
    require(set(attempt) == fields, f"Invalid attempt fields idx={idx}")
    require(valid_usage_counts(attempt["usage"]), f"Invalid attempt usage idx={idx}")
    error = attempt["error"]
    if not complete:
        require(attempt["status"] in RETRYABLE and prediction is None
                and (attempt["status"] != "request_error" or attempt["content"] is None)
                and isinstance(error, dict) and set(error) == {"type", "message"}
                and all(isinstance(v, str) for v in error.values()), f"Invalid failed attempt idx={idx}")
        return
    require(error is None and isinstance(attempt["content"], str), f"Invalid response idx={idx}")
    try:
        expected, audit, _ = parse_stage3_with_annotation(attempt["content"], record["sentence"])
        canonical_prediction(record["sentence"], prediction)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid successful attempt idx={idx}: {exc}") from exc
    require(prediction == expected and attempt["reconstruction"] == audit,
            f"Response and prediction differ idx={idx}")


def _validate_state(record, state):
    idx = record["idx"]
    initial = initial_state(record)
    require(state.keys() == initial.keys(), f"Invalid Fusion checkpoint fields idx={idx}")
    attempts = state["attempts"]
    require(isinstance(attempts, list), f"Invalid attempts idx={idx}")
    if not attempts:
        require(state == initial, f"Invalid initial checkpoint idx={idx}")
        return
    for attempt in attempts[:-1]:
        _validate_attempt(record, attempt, None)
    _validate_attempt(record, attempts[-1], state["prediction"])
    require(has_prediction(record) and state["status"] == attempts[-1]["status"],
            f"Invalid checkpoint history idx={idx}")


def _accept(state, attempt, prediction):
    state["attempts"].append(attempt)
    state.update(status=attempt["status"], prediction=prediction)


def commit(log, config_sha256, state, attempt, prediction):
    idx = state["idx"]
    require(state["status"] in READY, f"Unexpected Fusion result idx={idx}")
    update = {"idx": idx, "attempt": len(state["attempts"]) + 1,
              "result": {**attempt, "prediction": prediction}}
    with log.commit(bind_checkpoint(update, config_sha256)):
        _accept(state, attempt, prediction)


def load(root, records, config_sha256):
    saved = required_jsonl(root, "checkpoints.jsonl")
    require(records.keys() == saved.keys(), "Checkpoint queries differ")
    states = {idx: saved[idx] for idx in records}
    for idx, record in records.items():
        _validate_state(record, checked_checkpoint(states[idx], config_sha256))

    # A run compacts its predecessor's log before dispatching any retries.
    # Each sentence can therefore occur only once in the current log.
    seen = set()

    def apply(update):
        idx, number = update["idx"], update["attempt"]
        checked_checkpoint(update, config_sha256)
        require(set(update) == {"idx", "attempt", "result"}, "Invalid Fusion update fields")
        require(type(idx) is int and idx in states and idx not in seen, "Invalid or duplicate idx")
        seen.add(idx)
        state = states[idx]
        attempts = state["attempts"]
        require(type(number) is int and number > 0, f"Invalid attempt number idx={idx}")
        attempt = update["result"]
        require(isinstance(attempt, dict), f"Invalid result idx={idx}")
        prediction = attempt.pop("prediction")
        _validate_attempt(records[idx], attempt, prediction)
        if number == len(attempts):
            # The snapshot was replaced just before a crash during log cleanup.
            require(attempts[-1] == attempt and state["prediction"] == prediction,
                    f"Conflicting attempt idx={idx}")
            return
        require(number == len(attempts) + 1 and state["status"] in READY,
                f"Unexpected attempt idx={idx}")
        _accept(state, attempt, prediction)

    replay_updates(root, apply)
    return states


def snapshot_rows(states, identity):
    return (bind_checkpoint(state, identity) for state in states.values())


def compact(root, states, identity):
    path = root / UPDATES
    if path.exists():
        atomic_write_jsonl(root / "checkpoints.jsonl", snapshot_rows(states, identity))
        path.unlink()
