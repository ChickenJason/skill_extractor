"""Project per-attempt token counts from committed interaction rounds."""

from common.reflection_render import USAGE_FIELDS, empty_usage
from bidirectional_interaction.prompts import BRANCHES


def usage_rows(states, *, restoring=False):
    """Keep on-disk ordering stable, including retries of an earlier branch."""
    for state in states:
        idx = state.record["idx"]
        for r, step in enumerate(state.rounds, 1):
            for branch in BRANCHES:
                try:
                    attempts = step[branch]["usage_attempts"]
                    if restoring and not isinstance(attempts, list):
                        raise TypeError("Expected a list of usage attempts")
                    for number, item in enumerate(attempts, 1):
                        yield {"idx": idx, "round": r, "branch": branch, "attempt": number,
                               "status": item["status"], "usage": item["usage"]}
                except (KeyError, TypeError) as error:
                    raise ValueError(f"Cannot read usage idx={idx} round={r} {branch}") from error


def _counts():
    return {"calls": 0, **empty_usage(), "uncached_tokens": 0, "cache_hit_rate": None}


def add_usage(summary, number, branch, usage):
    """Update just the three counters affected by one committed attempt."""
    rounds, key = summary["by_round"], str(number)
    if key not in rounds:
        rounds[key] = {name: _counts() for name in BRANCHES}
    for bucket in (summary["overall"], summary["by_branch"][branch], rounds[key][branch]):
        bucket["calls"] += 1
        for field in USAGE_FIELDS:
            bucket[field] += usage[field]
        prompt, cached = bucket["prompt_tokens"], bucket["cached_tokens"]
        bucket["uncached_tokens"] = prompt - cached
        bucket["cache_hit_rate"] = cached / prompt if prompt else None


def usage_summary(rows=()):
    """Start empty, or recover once from the checkpoint instead of a possibly stale manifest."""
    summary = {"overall": _counts(), "by_branch": {b: _counts() for b in BRANCHES}, "by_round": {}}
    for row in rows:
        try:
            add_usage(summary, row["round"], row["branch"], row["usage"])
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"Cannot aggregate usage idx={row['idx']} round={row['round']} "
                f"{row['branch']} attempt={row['attempt']}"
            ) from error
    return summary
