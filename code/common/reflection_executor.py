"""Schedule independent reflection tasks while committing each stage on the caller."""

from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from time import perf_counter
from typing import Any

from common.checkpoint_log import CheckpointLog
from common.concurrent_executor import (
    MeasuredClient,
    Performance,
    run_ready_requests,
    thread_clients,
)
from common.failed_responses import FailedResponses, format_failure, request_failure
from common.io_utils import atomic_write_json, require
from common.qwen_runtime import create_client
from common.reflection_checkpoints import commit_stage, publish_groups
from common.reflection_render import normalized_usage
from common.run_contract import REFLECTION_STAGES
from common.skill_spans import parse_stage3_with_annotation


def run_reflection_step(client: Any, prompt: dict[str, Any], generation: dict[str, Any],
                        *, secrets: list[str] | None = None,
                        read_stage2: Callable[[str], dict] | None = None) -> dict[str, Any]:
    """Parse each reply once. Only a valid Stage 2 reply can commit the frozen Stage 3 task."""
    stage = prompt["stage"]
    try:
        raw = client.chat(deepcopy(prompt["messages"]), temperature=float(generation["temperature"]),
                          max_tokens=int(generation["max_tokens"]))
    except Exception as error:  # noqa: BLE001 - Record client failures for exact-stage retry.
        return request_failure(stage, error, secrets)
    content = None
    try:
        content = raw["content"]
        usage = normalized_usage(raw.get("usage"))
        require(isinstance(content, str), "Missing model response text")
        result = {"status": "complete", "content": content, "prediction": None, "error": None,
                  "workspace_payload": None, "usage": usage}
        if stage == "stage2" and read_stage2 is not None:
            result["workspace_payload"] = read_stage2(content)
            result["stage3_prompt"] = prompt["stage3_template"]
        elif stage == "stage3":
            result["prediction"], _, result["workspace_payload"] = parse_stage3_with_annotation(
                content, prompt["sentence"])
    except (ValueError, TypeError, KeyError) as error:
        return format_failure(stage, error, content, secrets)
    return result


def _remaining(state):
    return len(REFLECTION_STAGES) * state.rounds - len(state.responses)


class ReflectionPerformance(Performance):
    """Count a task once, at its final stage or first failure in this invocation."""

    def __init__(self, workers, tasks):
        super().__init__(workers)
        self.total_tasks = len(tasks)
        self.total_stages = sum(_remaining(state) for _, state in tasks)
        self.completed_stages = self.failed_stages = self.skipped_stages = 0

    def record_stage(self, state, client):
        self.record(None if state.status == "pending" else state.status, client)
        if state.status in ("pending", "complete"):
            self.completed_stages += 1
        else:
            self.failed_stages += 1
            # The failed stage was attempted. Its successors must wait for resume.
            self.skipped_stages += _remaining(state) - 1

    def snapshot(self):
        attempted = self.completed_stages + self.failed_stages
        elapsed = perf_counter() - self.started
        return {
            **super().snapshot(),
            "completed_stages": self.completed_stages,
            "failed_stages": self.failed_stages,
            "skipped_stages": self.skipped_stages,
            "requests_per_minute": round(60 * attempted / elapsed, 2) if elapsed else 0,
        }

    def stage_progress(self, active):
        attempted = self.completed_stages + self.failed_stages
        elapsed = perf_counter() - self.started
        remaining = self.total_stages - attempted - self.skipped_stages
        eta = elapsed * remaining / attempted if attempted else 0.0
        return (
            f"tasks={sum(self.statuses.values())}/{self.total_tasks} "
            f"stages={attempted}/{self.total_stages} skipped={self.skipped_stages} active={active} "
            f"{60 * attempted / max(elapsed, 1e-6):.1f} requests/min ETA={eta:.1f}s "
            f"errors={self.failed_stages} retries={self.retries}"
        )


def _schedule(ready, workers, request, commit, progress):
    """A (group, idx) is either ready, in flight, or finished for this invocation."""
    def prepare():
        if not ready:
            return None
        group, state = ready.popleft()
        prompt = state.next_prompt()
        if progress:
            progress(f"{group} idx={prompt['idx']} round={prompt['round']} {prompt['stage']}")
        return (group, state, prompt), prompt

    def publish(task, outcome, active):
        group, state, prompt = task
        commit(group, state, prompt, outcome, active)
        # has_pending() also includes failed stages eligible for a later resume.
        if active is not None and state.status == "pending":
            ready.appendleft((group, state))

    run_ready_requests(workers, prepare, request, publish,
                       pool_factory=ThreadPoolExecutor, thread_name="reflection")


def execute_reflections(root, manifest, groups, *, workers, credentials, client_factory,
                        run_step, progress):
    """Run standalone reflection only. All mutable state stays on the calling thread."""
    ready = deque((group, state) for group, rows in groups.items()
                  for state in rows.values() if state.has_pending())
    if not ready:
        manifest["status"] = "completed"
        atomic_write_json(root / "manifest.json", manifest)
        return False
    log = CheckpointLog(root)
    failures = FailedResponses(root, manifest)
    stats = ReflectionPerformance(workers, ready)
    settings = manifest["settings"]
    model = {**settings["model"], "provider": manifest["provider"]["resolved"]}
    api_key, base_url = credentials(model)
    generation = settings["generation"]

    def new_client():
        return create_client(api_key=api_key, base_url=base_url, model=model,
                             generation=generation, client_factory=client_factory)

    def request(prompt):
        client = MeasuredClient(get_client())
        client.stage = prompt["stage"]
        result = run_step(client, prompt, generation, secrets=[api_key])
        return result, client

    def commit(group, state, prompt, outcome, active):
        result, client = outcome
        failures.record(group, prompt, result, round=prompt["round"])
        commit_stage(log, manifest, group, state, prompt, result)
        stats.record_stage(state, client)
        if progress and active is not None:
            progress(f"{group} idx={prompt['idx']} round={prompt['round']} {prompt['stage']} "
                     f"status={result['status']} {stats.stage_progress(active)}")

    if progress:
        progress(f"Workers={workers} tasks={stats.total_tasks} stages={stats.total_stages}")

    def compact(*, interrupted):
        if not interrupted:
            manifest["status"] = "completed_with_errors" if stats.failed_stages else "completed"
        manifest["performance"] = {**stats.snapshot(), **log.metrics()}
        publish_groups(root, groups, manifest)

    manifest["status"] = "running"
    manifest["performance"] = {**stats.snapshot(), **log.metrics()}
    atomic_write_json(root / "manifest.json", manifest)
    with log.compact_on_exit(compact), thread_clients(new_client) as get_client:
        _schedule(ready, workers, request, commit, progress)
    return bool(stats.failed_stages)
