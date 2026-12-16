"""Schedule one independent adjudication per eligible sentence."""

from concurrent.futures import ThreadPoolExecutor

from common.concurrent_executor import MeasuredClient, run_ready_requests, thread_clients


def execute_fusion(pending, prompts, *, new_client, call, commit, stats, progress):
    remaining = iter(pending)

    def prepare():
        record = next(remaining, None)
        if record is None:
            return None
        idx = record["idx"]
        if progress:
            progress(f"idx={idx} requesting...")
        return idx, (prompts[idx]["messages"], record["sentence"])

    def request(payload):
        client = MeasuredClient(get_client())
        client.stage = "fusion"
        attempt, prediction = call(client, *payload)
        # Use the same normalized counts as usage.jsonl, including format errors.
        client.tokens = attempt["usage"]["total_tokens"]
        return attempt, prediction, client

    def publish(idx, outcome, active):
        attempt, prediction, client = outcome
        commit(idx, attempt, prediction, client)
        if progress and active is not None:
            progress(f"idx={idx} status={attempt['status']} {stats.progress(len(pending), active)}")

    if progress:
        progress(f"Workers={stats.workers} tasks={len(pending)}")
    with thread_clients(new_client) as get_client:
        run_ready_requests(stats.workers, prepare, request, publish,
                           pool_factory=ThreadPoolExecutor, thread_name="fusion")
