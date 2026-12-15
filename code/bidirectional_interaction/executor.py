"""Run frozen branch requests concurrently, advancing each sentence independently."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from time import perf_counter

from common.concurrent_executor import MeasuredClient, Performance, run_ready_requests, thread_clients
from bidirectional_interaction.prompts import BRANCHES


class InteractionPerformance(Performance):
    """Count one task per terminal sentence and one request per committed attempt."""

    def __init__(self, workers):
        super().__init__(workers)
        self.checkpoint_seconds = 0.0
        self.checkpoint_writes = 0
        self.failed_requests = 0

    def snapshot(self):
        data = super().snapshot()
        elapsed = perf_counter() - self.started
        requests = sum(self.calls.values())
        data["branch_latency_ms"] = data.pop("stage_latency_ms")
        return {
            **data,
            "requests": requests,
            "failed_requests": self.failed_requests,
            "requests_per_minute": round(60 * requests / elapsed, 2) if elapsed else 0,
            "checkpoint_seconds": round(self.checkpoint_seconds, 3),
            "checkpoint_writes": self.checkpoint_writes,
        }


def execute_interactions(pending, *, stats, new_client, call, save, record_usage, refresh, progress):
    """Only the caller owns QueryState, the ready queue, usage and output files."""
    waiting = deque(pending)
    ready = deque()
    remaining = {}
    clean = True

    def checkpoint(state, branch=None, result=None):
        nonlocal clean
        clean = False
        if branch is not None:
            state.accept(branch, result)
        started = perf_counter()
        save(state, branch, result)
        stats.checkpoint_seconds += perf_counter() - started
        stats.checkpoint_writes += 1
        if branch is not None:
            record_usage(state.rounds[-1]["round"], branch, result["usage"])
        clean = True

    def prepare():
        if not ready:
            if not waiting:
                return None
            state = waiting.popleft()
            if state.prepare_round():
                checkpoint(state)
            step = state.rounds[-1]
            number = step["round"]
            # Take this set once. A failed attempt can only re-enter on resume.
            branches = [b for b in BRANCHES if step[b]["status"] != "complete"]
            remaining[state.record["idx"], number] = set(branches)
            ready.extend((state, number, branch) for branch in branches)

        state, number, branch = ticket = ready.popleft()
        if progress:
            progress(f"idx={state.record['idx']} round={number}/{state.total_rounds} "
                     f"{branch} requesting...")
        return ticket, (branch, state.messages(branch), state.record["sentence"])

    def request(payload):
        branch, messages, sentence = payload
        client = MeasuredClient(get_client[branch]())
        client.stage = branch
        result = call(client, branch, messages, sentence)
        return result, client

    def publish(ticket, outcome, active):
        # A custom interrupt handler may have interrupted the append. Never compact
        # an uncommitted change or append more records after a possible torn tail.
        if not clean:
            return
        state, number, branch = ticket
        result, client = outcome
        key = state.record["idx"], number
        # Consuming the ticket also rejects a duplicate or stale result. Only the
        # unfinished sides of the current round were issued tickets.
        try:
            remaining[key].remove(branch)
        except KeyError as error:
            raise ValueError(f"Unexpected result idx={key[0]} round={number} {branch}") from error
        checkpoint(state, branch, result)

        finished = not remaining[key]
        if finished:
            del remaining[key]
        terminal = finished and state.status != "pending"
        stats.record(state.status if terminal else None, client)
        stats.failed_requests += int(result["status"] != "complete")
        if active is None:
            return
        if terminal:
            refresh()
        elif finished:
            # Prepare the next pair only when dispatch resumes. Any already queued
            # peer still has priority, including when the pool size is odd.
            waiting.appendleft(state)
        if progress:
            progress(f"idx={key[0]} round={number} {branch} status={result['status']} "
                     f"tasks={sum(stats.statuses.values())}/{len(pending)} "
                     f"requests={sum(stats.calls.values())} active={active} "
                     f"errors={stats.failed_requests} retries={stats.retries}")

    if progress:
        progress(f"Workers={stats.workers} tasks={len(pending)}")
    with ExitStack() as resources:
        get_client = {b: resources.enter_context(thread_clients(partial(new_client, b)))
                      for b in BRANCHES}
        try:
            run_ready_requests(stats.workers, prepare, request, publish,
                               pool_factory=ThreadPoolExecutor, thread_name="bidirectional")
        except KeyboardInterrupt:
            if clean:
                refresh(interrupted=True)
            raise
