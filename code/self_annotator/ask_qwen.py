"""Sample skill-annotation prompts with Qwen and preserve immutable raw responses."""

from __future__ import annotations

import argparse
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import cached_property, partial
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]

from common.run_contract import RUN_SCHEMA, SLOT_SCHEMA, annotation_identity_settings, checkpoint_identity  # noqa: E402
from common.concurrent_executor import (  # noqa: E402
    MeasuredClient, Performance, run_ready_requests, thread_clients,
)
from common.io_utils import (  # noqa: E402
    MissingEnvironmentVariable,
    SelfAnnotationRunPaths,
    atomic_write_jsonl,
    atomic_write_json,
    build_self_annotation_run_paths,
    expand_environment_references,
    load_json,
    redact_secrets,
    sha256_file,
    sha256_json,
    utc_now,
)
from common.qwen_client import (  # noqa: E402
    QwenClient,
    QwenRequestError,
    QwenSettings,
    expected_request_error,
)
from common.qwen_runtime import (  # noqa: E402
    apply_resolved_provider,
    require_credentials,
    require_resume_provider,
    resolve_provider,
)
from self_annotator.records import AttemptLog, check_resume_manifest  # noqa: E402
from common.consensus import aggregation_digest
from self_annotator.parse_answers import PARSER_VERSION
from self_annotator.config import validate_structure  # noqa: E402


logger = logging.getLogger("skill_sentence.ask_qwen")


ANNOTATION_RESPONSE_SCHEMA_NAME = "skill_inline_annotation"
ANNOTATION_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"annotated_sentence": {"type": "string"}},
    "required": ["annotated_sentence"],
    "additionalProperties": False,
}


def annotation_response_schema(config: dict[str, Any]) -> dict[str, Any] | None:
    """Validate the opt-in before resolving the annotation-specific schema."""
    model = config["model"]
    strict_schema = model.get("strict_schema", False)
    if not isinstance(strict_schema, bool):
        raise TypeError("model.strict_schema must be a boolean")
    if not strict_schema:
        return None
    if model.get("structured_output", True) is not True:
        raise ValueError("model.strict_schema=true requires model.structured_output=true")
    if resolve_provider(config) != "openai":
        raise ValueError("model.strict_schema=true requires the openai provider")
    return deepcopy(ANNOTATION_RESPONSE_SCHEMA)


def validate_prompt_records(value: Any) -> list[dict[str, Any]]:
    """Validate the saved records' structure without rendering the template again."""
    if not isinstance(value, list):
        raise TypeError("Prompt file root must be a JSON list")

    indexes: set[int] = set()
    required = {"idx", "sentence", "prompt"}
    for position, item in enumerate(value):
        if not isinstance(item, dict):
            raise TypeError(f"prompt[{position}] must be an object")
        if set(item) != required:
            raise ValueError(f"prompt[{position}] must contain only idx, sentence and prompt")
        idx = item["idx"]
        sentence = item["sentence"]
        prompt = item["prompt"]
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise TypeError(f"prompt[{position}].idx must be an integer")
        if idx in indexes:
            raise ValueError(f"Duplicate prompt idx: {idx}")
        if not isinstance(sentence, str) or not sentence.strip():
            raise ValueError(f"prompt[{position}].sentence must be non-empty")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"prompt[{position}].prompt must be non-empty")
        indexes.add(idx)
    return value


def validate_config(config: dict[str, Any]) -> dict[str, Any] | None:
    validate_structure(config)
    if not isinstance(config, RuntimeConfig):
        for field in ("api_key", "base_url"):
            if not isinstance(config["provider"].get(field), str) or not config["provider"][field].strip():
                raise ValueError(f"provider.{field} must be non-empty")

    model = config["model"]
    if not isinstance(model.get("name"), str) or not model["name"].strip():
        raise ValueError("model.name must be non-empty")
    response_schema = annotation_response_schema(config)

    generation = config["generation"]
    if type(generation.get("samples")) is not int or generation["samples"] != 5:
        raise ValueError("generation.samples must be exactly 5")
    if not isinstance(generation.get("max_tokens"), int) or generation["max_tokens"] < 1:
        raise ValueError("generation.max_tokens must be a positive integer")
    if not isinstance(generation.get("max_retries"), int) or generation["max_retries"] < 1:
        raise ValueError("generation.max_retries must be a positive integer")
    if not isinstance(generation.get("temperature"), (int, float)):
        raise TypeError("generation.temperature must be numeric")
    if generation["temperature"] < 0:
        raise ValueError("generation.temperature must be non-negative")
    if not isinstance(generation.get("timeout_seconds"), (int, float)) or generation["timeout_seconds"] <= 0:
        raise ValueError("generation.timeout_seconds must be positive")

    output = config["output"]
    if not isinstance(output.get("runs_root"), str) or not output["runs_root"].strip():
        raise ValueError("output.runs_root must be non-empty")
    return response_schema


class RuntimeConfig(dict):
    """One validated configuration per run. Offline recovery needs no API key."""

    def __init__(self, value: dict[str, Any]):
        if not isinstance(value, dict):
            raise TypeError("Qwen config root must be a JSON object")
        provider = {k: v for k, v in value["provider"].items() if k not in ("api_key", "base_url")}
        super().__init__(expand_environment_references({**value, "provider": provider}))
        self.response_schema = validate_config(self)

    @cached_property
    def credentials(self) -> tuple[str, str]:
        try:
            api_key, base_url = require_credentials(self)
        except ValueError as exc:
            raise MissingEnvironmentVariable(str(exc)) from exc
        if not api_key.strip() or not base_url.strip():
            raise ValueError("Provider credentials cannot contain only whitespace")
        self["provider"].update(api_key=api_key, base_url=base_url)
        return api_key, base_url


def _response_schema(config: dict[str, Any]) -> dict[str, Any] | None:
    return config.response_schema if isinstance(config, RuntimeConfig) else annotation_response_schema(config)


def build_client(config: dict[str, Any], *, client: Any | None = None) -> QwenClient:
    response_schema = _response_schema(config)
    api_key, base_url = config.credentials if isinstance(config, RuntimeConfig) else require_credentials(config)
    model = config["model"]
    generation = config["generation"]
    settings = QwenSettings(
        chat_model=model["name"],
        base_url=base_url,
        enable_thinking=bool(model.get("enable_thinking", False)),
        structured_output=bool(model.get("structured_output", True)),
        timeout_seconds=float(generation["timeout_seconds"]),
        max_retries=int(generation["max_retries"]),
        provider=resolve_provider(config),
        response_schema=response_schema,
        response_schema_name=ANNOTATION_RESPONSE_SCHEMA_NAME,
    )
    return QwenClient(api_key=api_key, settings=settings, client=client)


def build_run_paths(config: dict[str, Any], run_id: str) -> SelfAnnotationRunPaths:
    return build_self_annotation_run_paths(PROJECT_ROOT, config["output"], run_id)


def settings_payload(
    *,
    prompt_input_path: Path,
    source_input_path: Path,
    source_input_sha256: str | None = None,
    records: list[dict[str, Any]],
    config: dict[str, Any],
    limit: int | None,
) -> dict[str, Any]:
    response_schema = _response_schema(config)
    source_path = source_input_path.resolve()
    input_sha256 = source_input_sha256 if source_input_sha256 is not None else sha256_file(source_path)
    return {
        "annotation_schema": config["annotation_schema"],
        "sampling_schema": SLOT_SCHEMA,
        "parser": PARSER_VERSION,
        "aggregation_sha256": aggregation_digest(config),
        "selected_sentences_sha256": sha256_json(sorted((r["idx"], r["sentence"]) for r in records)),
        "consensus_schema": config["consensus_schema"],
        "input_path": str(source_path),
        "input_sha256": input_sha256,
        "prompt_input_path": str(prompt_input_path.resolve()),
        "dataset_id": f"sentence-dataset-{input_sha256[:16]}",
        "selected_count": len(records),
        "selected_indexes_sha256": sha256_json([record["idx"] for record in records]),
        "limit": limit,
        "model": {
            "name": config["model"]["name"],
            "enable_thinking": bool(config["model"].get("enable_thinking", False)),
            "structured_output": bool(config["model"].get("structured_output", True)),
            "strict_schema": response_schema is not None,
            "response_schema_name": (
                ANNOTATION_RESPONSE_SCHEMA_NAME if response_schema is not None else None
            ),
            "response_schema_sha256": (
                sha256_json(response_schema) if response_schema is not None else None
            ),
        },
        "generation": config["generation"],
        "aggregation": dict(config["aggregation"]),
    }


def validate_source_alignment(
    source_path: Path,
    prompt_records: list[dict[str, Any]],
    limit: int | None,
) -> None:
    value = load_json(source_path)
    if not isinstance(value, list):
        raise TypeError("Source sentence file root must be a JSON list")
    source = value[:limit] if limit is not None else value
    expected = [(record["idx"], record["sentence"]) for record in prompt_records]
    actual = [
        (record.get("idx"), record.get("sentence"))
        if isinstance(record, dict)
        else (None, None)
        for record in source
    ]
    if actual != expected:
        raise ValueError("Source sentences do not align with the prompt snapshot")


def load_resume_manifest(paths, settings, config, *, raw_manifest=None):
    if raw_manifest is None:
        if not paths.manifest.is_file():
            raise FileNotFoundError(f"Cannot resume without manifest: {paths.manifest}")
        raw_manifest = load_json(paths.manifest)
    manifest = check_resume_manifest(raw_manifest)
    if manifest.get("run_id") != paths.root.name or manifest.get("run_kind") == "offline_reaggregation":
        raise ValueError("Expected the original self-annotation run. Use a new run-id.")
    if annotation_identity_settings(manifest["settings"]) != annotation_identity_settings(settings):
        raise ValueError("Resume configuration does not match the existing run manifest")
    require_resume_provider(manifest, config)
    return manifest


def create_manifest(
    paths: SelfAnnotationRunPaths,
    *,
    settings: dict[str, Any],
    config: dict[str, Any],
    base_url: str | None,
    records: list[dict[str, Any]] = (),
    status: str = "running",
) -> dict[str, Any]:
    if paths.root.exists():
        unexpected = [path for path in paths.root.iterdir() if path != paths.prompts]
        if unexpected:
            raise FileExistsError(
                f"Run directory already contains files: {paths.root}. "
                "Use --resume or another run-id."
            )
    paths.root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": RUN_SCHEMA,
        "mode": "self_annotation",
        "run_kind": "online",
        "publication_status": "collecting",
        "run_id": paths.root.name,
        "status": status,
        "created_at": utc_now(),
        "provider": {
            "name": config["provider"]["name"],
            "base_url": base_url,
            "api_key": "<configured>",
        },
        "settings": settings,
    }
    apply_resolved_provider(manifest, config, name=config["provider"]["name"])
    manifest["config_sha256"] = checkpoint_identity(manifest)
    journal = AttemptLog(paths.root, manifest, records)
    journal.begin()
    atomic_write_json(paths.manifest, manifest)
    return manifest


def configure_logging(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)


def close_logging() -> None:
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


def generate_response_per_query(
    client: QwenClient,
    query: dict[str, Any],
    generation: dict[str, Any],
    *,
    sample_index: int = 0,
) -> dict[str, Any]:
    try:
        response = client.chat(
            [{"role": "user", "content": query["prompt"]}],
            temperature=float(generation["temperature"]),
            max_tokens=int(generation["max_tokens"]),
        )
        return {
            "sample_index": sample_index,
            "status": "ok",
            **response,
            "error": None,
        }
    except QwenRequestError as error:
        if not expected_request_error(error):
            raise
        return {
            "sample_index": sample_index,
            "status": "failed",
            "content": None,
            "finish_reason": None,
            "latency_ms": None,
            "attempts": error.attempts,
            "response_id": None,
            "response_format": client.client.settings.response_format if isinstance(client, MeasuredClient) else client.settings.response_format,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "error": {
                "type": error.__class__.__name__,
                "message": str(error),
                "retriable": error.retriable,
            },
        }


def summarize_responses(latest: dict[int, dict[str, Any]], expected_count: int) -> dict[str, Any]:
    statuses: dict[str, int] = {}
    total_calls = 0
    total_tokens = 0
    for record in latest.values():
        status = str(record.get("status", "unknown"))
        statuses[status] = statuses.get(status, 0) + 1
        for sample in record.get("samples", []):
            total_calls += 1
            total_tokens += int(sample.get("usage", {}).get("total_tokens", 0) or 0)
    return {
        "updated_at": utc_now(),
        "expected_records": expected_count,
        "latest_records": len(latest),
        "statuses": statuses,
        "total_calls": total_calls,
        "total_tokens": total_tokens,
    }


def _sample_pending(get_client, journal, generation, fail_fast, performance):
    """Keep one live call per sentence. Only the main thread commits attempts."""
    grouped = {}
    for idx, pos in journal.targets:
        grouped.setdefault(idx, deque()).append(pos)
    waiting = iter(grouped)
    ready = deque()
    failed = set()
    clean = True

    def prepare():
        if ready:
            idx = ready.popleft()
        elif fail_fast and failed:
            return None
        else:
            idx = next(waiting, None)
        if idx is None:
            return None
        pos = grouped[idx].popleft()
        return (idx, pos), (journal.prompts[idx], pos)

    def request(payload):
        prompt, pos = payload
        client = MeasuredClient(get_client())
        client.stage = f"sample_{pos}"
        sample = generate_response_per_query(client, prompt, generation, sample_index=pos)
        return sample, client

    def publish(ticket, outcome, active):
        nonlocal clean
        if not clean:
            return
        idx, pos = ticket
        sample, client = outcome
        if sample["sample_index"] != pos:
            raise ValueError("Unexpected sample position")
        clean = False
        journal.commit(idx, sample)
        clean = True
        if sample["status"] == "failed":
            failed.add(idx)
        status = None
        if grouped[idx]:
            ready.append(idx)
        else:
            status = "request_error" if idx in failed else "complete"
        performance.record(status, client)
        if active is not None:
            logger.info("idx=%s status=%s", idx, sample["status"])

    run_ready_requests(performance.workers, prepare, request, publish,
                       pool_factory=ThreadPoolExecutor, thread_name="self-annotator")
    if failed and fail_fast:
        raise RuntimeError(f"Qwen sampling failed for idx={min(failed)}")


def sample_run(paths, config, records, *, previous, resumed=False,
               fail_fast, workers=1, journal=None):
    manifest = previous
    if journal is None:
        journal = AttemptLog(paths.root, manifest, records).replay(repair=True)
    need_round = resumed and (manifest["publication_status"] == "published" or journal.targets)
    pending = list(journal.pending()) if need_round else list(journal.targets)
    api_key, base_url = config.credentials if pending else ("", None)
    if pending and need_round:
        journal.begin()
        manifest.update(status="running", publication_status="collecting", resumed_at=utc_now())
        manifest["provider"]["base_url"] = base_url
        atomic_write_json(paths.manifest, manifest)
    if pending:
        performance = Performance(workers)
        try:
            configure_logging(paths.log)
            with thread_clients(partial(build_client, config)) as get_client:
                _sample_pending(get_client, journal, config["generation"], fail_fast, performance)
        except (Exception, KeyboardInterrupt) as error:
            manifest["checkpoint_progress"] = journal.progress()
            manifest["performance"] = performance.snapshot()
            if isinstance(error, Exception):
                manifest.update(status="failed", failed_at=utc_now(),
                                error={"type": type(error).__name__,
                                       "message": redact_secrets(str(error), [api_key])})
            atomic_write_json(paths.manifest, manifest)
            raise
        finally:
            close_logging()
        manifest["performance"] = performance.snapshot()
    latest = journal.records()
    if not journal.path.exists():
        atomic_write_jsonl(journal.path, [])
    atomic_write_jsonl(journal.snapshot, latest.values())
    summary = summarize_responses(latest, len(records))
    summary.update(committed_calls=len(journal.digests),
                   retry_calls=len(journal.digests) - 5 * len(records),
                   committed_tokens=journal.tokens)
    manifest.update(checkpoint_progress=journal.progress(), summary=summary, status="running",
                    publication_status="postprocessing", raw_sha256=sha256_file(journal.snapshot),
                    attempts_sha256=sha256_file(journal.path))
    for key in ("error", "failed_at", "completed_at"):
        manifest.pop(key, None)
    atomic_write_json(paths.manifest, manifest)
    return manifest, latest


def add_workers_argument(parser: argparse.ArgumentParser) -> None:
    def positive_count(value: str) -> int:
        count = int(value)
        if count < 1:
            raise argparse.ArgumentTypeError("must be positive")
        return count

    parser.add_argument("--workers", type=positive_count, default=1, metavar="N",
                        help="Maximum concurrent sentences (default: 1).")
