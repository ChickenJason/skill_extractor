"""Project per-attempt token counts from committed interaction rounds."""

from common.io_utils import require
from common.reflection_render import accumulate_usage, empty_usage_summary, valid_usage_counts
from common.skill_spans import canonical_prediction
from bidirectional_interaction.prompts import BRANCHES


def usage_rows(states, *, restoring=False):
    """Keep on-disk ordering stable, including retries of an earlier branch."""
    for state in states:
        idx = state.record["idx"]
        for r, step in enumerate(state.rounds, 1):
            for branch in BRANCHES:
                try:
                    # Check earlier predictions during the one recovery scan used for totals.
                    if restoring and r < len(state.rounds):
                        slot = step[branch]
                        require(slot["status"] == "complete" and canonical_prediction(
                            state.record["sentence"], slot["prediction"]) == slot["prediction"],
                            f"Invalid prediction idx={idx} round={r} {branch}")
                    attempts = step[branch]["usage_attempts"]
                    if restoring and not isinstance(attempts, list):
                        raise TypeError("Expected a list of usage attempts")
                    for number, item in enumerate(attempts, 1):
                        if restoring:
                            require(valid_usage_counts(item["usage"]),
                                    f"Invalid usage idx={idx} round={r} {branch}")
                        yield {"idx": idx, "round": r, "branch": branch, "attempt": number,
                               "status": item["status"], "usage": item["usage"]}
                except (KeyError, TypeError) as error:
                    raise ValueError(f"Cannot read usage idx={idx} round={r} {branch}") from error


def add_usage(summary, number, branch, usage):
    """Update just the three counters affected by one committed attempt."""
    rounds, key = summary["by_round"], str(number)
    if key not in rounds:
        rounds[key] = {name: empty_usage_summary() for name in BRANCHES}
    for bucket in (summary["overall"], summary["by_branch"][branch], rounds[key][branch]):
        accumulate_usage(bucket, usage)


def usage_summary(rows=()):
    """Start empty, or recover once from the checkpoint instead of a possibly stale manifest."""
    summary = {"overall": empty_usage_summary(), "by_round": {},
               "by_branch": {b: empty_usage_summary() for b in BRANCHES}}
    for row in rows:
        try:
            add_usage(summary, row["round"], row["branch"], row["usage"])
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"Cannot aggregate usage idx={row['idx']} round={row['round']} "
                f"{row['branch']} attempt={row['attempt']}"
            ) from error
    return summary
