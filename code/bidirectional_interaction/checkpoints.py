"""Append one frozen pair or branch result per commit, compact into the full snapshot."""

from common.checkpoint_log import UPDATES, replay_updates as replay_log
from common.io_utils import append_jsonl, atomic_write_jsonl, require
from common.run_contract import bind_checkpoint, checked_checkpoint
from bidirectional_interaction.prompts import BRANCHES


def save_update(root, state, branch=None, result=None):
    step = state.rounds[-1]
    update = {"idx": state.record["idx"], "round": step["round"]}
    if branch is None:
        update["workspaces"] = {b: step[b]["workspace"] for b in BRANCHES}
    else:
        update.update(branch=branch, attempt=len(step[branch]["usage_attempts"]), result=result)
    # A newline terminates the record. append_jsonl flushes and fsyncs before returning.
    append_jsonl(root / UPDATES, bind_checkpoint(update, state.identity))


def replay_updates(root, by_idx):
    def apply(update):
        require(type(update.get("idx")) is int, "Invalid update index")
        state = by_idx[update["idx"]]
        state.replay(checked_checkpoint(update, state.identity))

    replay_log(root, apply)


def save_snapshot(root, states):
    atomic_write_jsonl(root / "checkpoints.jsonl",
                       (bind_checkpoint(state.checkpoint(), state.identity) for state in states))
    # If interrupted here the old log is still safe to replay against this snapshot.
    (root / UPDATES).unlink(missing_ok=True)
