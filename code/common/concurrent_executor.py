"""Bounded scheduling for conversations and dependent requests with a single writer."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from math import isfinite
from queue import Empty, SimpleQueue
import signal
from threading import Event, Lock, current_thread, local, main_thread
from time import perf_counter
from typing import Any, Callable


@contextmanager
def defer_ctrl_c():
    """Finish a short main-thread update before honouring the CLI's default Ctrl+C."""
    if (current_thread() is not main_thread()
            or signal.getsignal(signal.SIGINT) is not signal.default_int_handler):
        yield
        return
    interrupted = False

    def remember(signum, frame):
        nonlocal interrupted
        interrupted = True

    previous = signal.signal(signal.SIGINT, remember)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
    if interrupted:
        raise KeyboardInterrupt()


def run_ready_requests(workers, prepare, request, publish, *, pool_factory, thread_name):
    """Only request(payload) runs off-thread. Prepare returns (ticket, payload) or None.

    Publish may make more work ready. During shutdown active=None means commit
    the result without dispatching successors or invoking progress callbacks.
    """
    def next_item():
        # Preparing a new round can itself commit a frozen workspace. Finish that
        # write before observing Ctrl+C, but do not submit the request afterwards.
        with defer_ctrl_c():
            return prepare()

    if workers == 1:
        while (item := next_item()) is not None:
            ticket, payload = item
            outcome = request(payload)
            with defer_ctrl_c():
                publish(ticket, outcome, 0)
        return

    completed = SimpleQueue()
    pending = {}
    pool = pool_factory(max_workers=workers, thread_name_prefix=thread_name)
    interrupted = False
    try:
        while True:
            while len(pending) < workers:
                item = next_item()
                if item is None:
                    break
                ticket, payload = item
                with defer_ctrl_c():
                    future = pool.submit(request, payload)
                    pending[future] = ticket
                    future.add_done_callback(completed.put)
            if not pending:
                break
            try:
                # Poll so the main thread can receive Ctrl+C on Windows.
                future = completed.get(timeout=0.2)
            except Empty:
                continue
            with defer_ctrl_c():
                ticket = pending.pop(future)
                publish(ticket, future.result(), len(pending))
    except KeyboardInterrupt:
        interrupted = True
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        if interrupted:
            # A disk/write error instead aborts without any further commits.
            for future, ticket in pending.items():
                if not future.cancelled() and future.exception() is None:
                    with defer_ctrl_c():
                        publish(ticket, future.result(), None)


@dataclass(frozen=True)
class Conversation:
    record: dict[str, Any]
    sample_id: int | None = None

    @property
    def label(self) -> str:
        label = f"idx={self.record['idx']}"
        if self.sample_id is not None:
            label += f" sample={self.sample_id}"
        return label


@contextmanager
def thread_clients(create_client: Callable[[], Any]):
    """Reuse one client per thread and close all clients after the pool stops."""
    clients = local()
    registration = Lock()

    def get_client():
        if not hasattr(clients, "client"):
            clients.client = create_client()
            close = getattr(clients.client, "close", None)
            if callable(close):
                with registration:
                    resources.callback(close)
        return clients.client

    with ExitStack() as resources:
        yield get_client


class MeasuredClient:
    """Collect only numeric request data, including failures without an audit record."""

    def __init__(self, client: Any):
        self.client = client
        self.stage = ""
        self.latencies: dict[str, float] = {}
        self.tokens = 0
        self.retries = 0

    def _count_retries(self, attempts):
        if type(attempts) is int and attempts > 1:
            self.retries += attempts - 1

    def chat(self, *args, **kwargs):
        started = perf_counter()
        try:
            response = self.client.chat(*args, **kwargs)
        except Exception as error:
            self._count_retries(getattr(error, "attempts", None))
            raise
        finally:
            self.latencies[self.stage] = (perf_counter() - started) * 1000
        if isinstance(response, dict):
            # Leave malformed responses to the caller's normal format checks.
            latency = response.get("latency_ms")
            if type(latency) in (int, float) and latency >= 0 and isfinite(latency):
                self.latencies[self.stage] = latency
            usage = response.get("usage")
            if isinstance(usage, dict) and type(usage.get("total_tokens")) is int and usage["total_tokens"] >= 0:
                self.tokens += usage["total_tokens"]
            self._count_retries(response.get("attempts"))
        return response


class Performance:
    """Main-thread counters for one online invocation, separate from resume settings."""

    def __init__(self, workers: int):
        if type(workers) is not int or workers < 1:
            raise ValueError("--workers must be positive")
        self.workers = workers
        self.started = perf_counter()
        self.statuses = Counter()
        self.latency = Counter()
        self.calls = Counter()
        self.tokens = 0
        self.retries = 0

    def record(self, status: str | None, client: MeasuredClient) -> None:
        """Include request metrics even when a task has no terminal status yet."""
        if status is not None:
            self.statuses[status] += 1
        self.latency.update(client.latencies)
        self.calls.update(client.latencies.keys())
        self.tokens += client.tokens
        self.retries += client.retries

    def snapshot(self) -> dict[str, Any]:
        elapsed = perf_counter() - self.started
        done = sum(self.statuses.values())
        return {
            "workers": self.workers,
            "elapsed_seconds": round(elapsed, 3),
            "completed_tasks": self.statuses["complete"],
            "failed_tasks": done - self.statuses["complete"],
            "tasks_per_minute": round(60 * done / elapsed, 2) if elapsed else 0,
            "stage_latency_ms": {
                stage: round(total / self.calls[stage], 2) for stage, total in self.latency.items()
            },
            "retry_count": self.retries,
            "total_tokens": self.tokens,
        }

    def progress(self, total: int, active: int) -> str:
        done = sum(self.statuses.values())
        elapsed = perf_counter() - self.started
        eta = elapsed * (total - done) / done if done else 0.0
        ratio = done / total if total else 1.0
        return (
            f"{done}/{total} ({ratio:.1%}) active={active} "
            f"{60 * done / max(elapsed, 1e-6):.1f} tasks/min "
            f"elapsed={elapsed:.1f}s ETA={eta:.1f}s "
            f"request_errors={self.statuses['request_error']} "
            f"format_errors={self.statuses['format_error']} retries={self.retries}"
        )


def execute_conversations(
    tasks: list[Conversation], *, create_client: Callable[[], Any],
    run_conversation: Callable, generation: dict[str, Any], secrets: list[str],
    commit: Callable[[Conversation, dict[str, Any]], None],
    progress: Callable[[str], None] | None, performance: Performance,
) -> None:
    """Bound outstanding futures; run commit and progress only on the calling thread."""
    if not tasks:
        return
    workers = performance.workers
    if progress:
        progress(f"Workers={workers} tasks={len(tasks)}")
    stopping = Event()
    events: SimpleQueue[Future | str] = SimpleQueue()

    def execute(task: Conversation):
        client = MeasuredClient(get_client())

        def on_stage(stage: str) -> None:
            # Called outside the provider exception handler, before each request.
            if stopping.is_set():
                raise CancelledError()
            client.stage = stage
            if progress:
                detail = f"Stage {stage[-1]}/3 requesting..." if task.sample_id is None else stage
                message = f"{task.label} {detail}"
                if workers == 1:
                    progress(message)
                else:
                    events.put(message)

        result = run_conversation(
            client, task.record, generation, secrets=secrets, on_stage=on_stage,
            include_audit=task.sample_id is None,
        )
        return task, result, client

    def publish(outcome, active: int) -> None:
        task, result, client = outcome
        performance.record(result["status"], client)
        commit(task, result)
        if progress:
            progress(f"{task.label} status={result['status']} "
                     f"{performance.progress(len(tasks), active)}")

    with thread_clients(create_client) as get_client:
        if workers == 1:
            for task in tasks:
                publish(execute(task), 0)
            return

        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="conversation")
        pending: set[Future] = set()
        remaining = iter(tasks)

        def submit_next() -> None:
            task = next(remaining, None)
            if task is not None:
                future = pool.submit(execute, task)
                pending.add(future)
                future.add_done_callback(events.put)

        interrupted = False
        try:
            for _ in range(min(workers, len(tasks))):
                submit_next()
            while pending:
                try:
                    # Timed waits let Windows deliver Ctrl+C between requests.
                    event = events.get(timeout=0.2)
                except Empty:
                    continue
                if isinstance(event, str):
                    progress(event)
                    continue
                pending.remove(event)
                publish(event.result(), len(pending))
                submit_next()
        except KeyboardInterrupt:
            interrupted = True
            raise
        finally:
            stopping.set()
            pool.shutdown(wait=True, cancel_futures=True)
            if interrupted:
                # Save conversations which finished their last request during shutdown.
                for future in pending:
                    if not future.cancelled() and future.exception() is None:
                        publish(future.result(), 0)
