"""Baseline inference: keep attempts as the authoritative, permanent checkpoint."""

from functools import partial

from common.checkpoint_log import CheckpointLog
from common.concurrent_executor import Conversation, Performance, execute_conversations
from common.inference_outputs import latest_attempts, same_resume_settings
from common.io_utils import atomic_write_json, utc_now
from common.qwen_runtime import apply_resolved_provider, require_resume_provider
from common.run_contract import RUN_SCHEMA, baseline_prompts, prompt_hashes, read_baseline


def prepare_inference(root, branch, generated, templates, settings, inputs, model, config,
                      *, resume, same_snapshot):
    path = root / "prompts" / "records.json"
    if resume:
        if not (root / "manifest.json").is_file() or not path.is_file():
            raise FileNotFoundError(f"Cannot resume without manifest and prompt snapshot: {root}")
        manifest = read_baseline(root, branch)
        if (manifest.get("run_id") != root.name
                or not same_resume_settings(manifest.get("compatibility"), settings)):
            raise ValueError("Resume settings differ. Use a new run-id.")
        require_resume_provider(manifest, model, config)
        prompts = baseline_prompts(root, manifest, templates)
        if not same_snapshot(prompts, generated):
            raise ValueError("Resume prompts differ. Use a new run-id.")
        manifest["resumed_at"] = utc_now()
        return prompts, manifest

    manifest = {
        "schema_version": RUN_SCHEMA, "mode": "inference", "branch": branch,
        "run_id": root.name, "created_at": utc_now(), "status": "running",
        "compatibility": settings, **prompt_hashes(templates, generated),
        "vector_dimension": inputs["dimension"],
        "eligible_examples": inputs["eligible_examples"],
    }
    apply_resolved_provider(manifest, model, config, name=config["provider"]["name"])
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(path, generated)
    return generated, manifest


def execute_inference(root, prompts, manifest, *, workers, credentials, create_client,
                      run_conversation, write_outputs, append_attempt, progress):
    """Share commit, recovery and output timing across TRF and Helpfulness."""
    log = CheckpointLog(root, filename="attempts.jsonl", append=append_attempt)
    latest, attempts = latest_attempts(log.path, {record["idx"] for record in prompts})
    pending = [Conversation(p) for p in prompts if latest.get(p["idx"], {}).get("status") != "complete"]
    manifest_path = root / "manifest.json"

    def report(message):
        if progress:
            progress(message)

    def publish(*, interrupted=False):
        # Rebuild all four aligned files and count historical usage only once.
        summary = write_outputs(root, prompts, attempts, latest)
        manifest["summary"] = summary
        if not interrupted:
            complete = summary["statuses"].get("complete", 0) == len(prompts)
            manifest["status"] = "completed" if complete else "completed_with_errors"
            if pending or "completed_at" not in manifest:
                manifest["completed_at"] = utc_now()
        atomic_write_json(manifest_path, manifest)

    ready_message = (f"Online inference: total={len(prompts)}, "
                     f"already_complete={len(prompts) - len(pending)}, pending={len(pending)}")
    if not pending:
        report(ready_message)
        # A previous process may have died after its last append or midway through
        # publishing. No credentials or clients are needed to repair the outputs.
        publish()
        report(f"All queries already complete; output={root}")
        return {"run_root": str(root), **manifest["summary"]}

    api_key, base_url = credentials()
    performance = Performance(workers)
    manifest["provider"]["base_url"] = base_url
    manifest["status"] = "running"
    manifest.pop("completed_at", None)
    manifest.pop("summary", None)
    manifest["performance"] = {**performance.snapshot(), **log.metrics()}
    atomic_write_json(manifest_path, manifest)

    def commit(task, attempt):
        idx = task.record["idx"]
        if attempt["idx"] != idx:
            raise ValueError(f"Unexpected attempt for idx={idx}")
        with log.commit(attempt):
            attempts.append(attempt)
            latest[idx] = attempt

    def finish(*, interrupted):
        manifest["performance"] = {**performance.snapshot(), **log.metrics()}
        publish(interrupted=interrupted)

    with log.compact_on_exit(finish):
        report(ready_message)
        execute_conversations(
            pending, create_client=partial(create_client, api_key=api_key, base_url=base_url),
            run_conversation=run_conversation, generation=manifest["compatibility"]["generation"],
            secrets=[api_key], progress=progress, performance=performance, commit=commit,
        )
    summary = manifest["summary"]
    report(f"Run finished: statuses={summary['statuses']}; output={root}")
    return {"run_root": str(root), **summary}
