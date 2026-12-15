"""Append one frozen pair or branch result per commit, compact into the full snapshot."""

import json

from common.io_utils import append_jsonl, atomic_write_jsonl
from bidirectional_interaction.prompts import BRANCHES, require


UPDATES = "checkpoint_updates.jsonl"


def save_update(root, state, branch=None, result=None):
    step = state.rounds[-1]
    update = {"idx": state.record["idx"], "round": step["round"]}
    if branch is None:
        update["workspaces"] = {b: step[b]["workspace"] for b in BRANCHES}
    else:
        update.update(branch=branch, attempt=len(step[branch]["usage_attempts"]), result=result)
    # A newline terminates the record. append_jsonl flushes and fsyncs before returning.
    append_jsonl(root / UPDATES, update)


def replay_updates(root, by_idx):
    path = root / UPDATES
    if not path.exists():
        return
    # Read bytes so a torn UTF-8 sequence at the very end cannot hide prior commits.
    with path.open("rb") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.endswith(b"\n"):
                break
            try:
                update = json.loads(line)
                require(isinstance(update, dict) and type(update.get("idx")) is int,
                        "Invalid update index")
                by_idx[update["idx"]].replay(update)
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"Invalid {UPDATES} line {line_number}: {error}") from error


def save_snapshot(root, states):
    atomic_write_jsonl(root / "checkpoints.jsonl", (state.checkpoint() for state in states))
    # If interrupted here the old log is still safe to replay against this snapshot.
    (root / UPDATES).unlink(missing_ok=True)
