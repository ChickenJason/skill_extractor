"""Sample skill-annotation prompts with Qwen and preserve immutable raw responses."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import cached_property, partial
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.run_contract import RUN_SCHEMA, require_run  # noqa: E402
from common.concurrent_executor import (  # noqa: E402
    MeasuredClient, Performance, run_ready_requests, thread_clients,
)
from common.io_utils import (  # noqa: E402
    MissingEnvironmentVariable,
    SelfAnnotationRunPaths,
    append_jsonl,
    atomic_write_json,
    build_self_annotation_run_paths,
    expand_environment_references,
    load_json,
    read_jsonl,
    redact_secrets,
    resolve_project_path,
    sha256_file,
    sha256_json,
    utc_now,
)
from common.qwen_client import (  # noqa: E402
    QwenClient,
    QwenRequestError,
    QwenSettings,
)
from common.qwen_runtime import (  # noqa: E402
    apply_resolved_provider,
    require_credentials,
    require_resume_provider,
    resolve_provider,
)
from self_annotator import generate_prompts  # noqa: E402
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


def validate_prompt_records(
    value: Any, template: str, limit: int | None = None,
) -> list[dict[str, Any]]:
    """Check the selected snapshot against the same renderer used for a fresh run."""
    if limit is not None and limit < 0:
        raise ValueError("--limit must be non-negative")
    if not isinstance(value, list):
        raise TypeError("Prompt file root must be a JSON list")

    indexes: set[int] = set()
    records: list[dict[str, Any]] = []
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
        records.append(item)
    selected = records[:limit] if limit is not None else records
    for item in selected:
        if item["prompt"] != generate_prompts.render_prompt(template, item["sentence"]):
            raise ValueError(f"Prompt differs from the current template for idx={item['idx']}. Use a new run-id.")
    return selected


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
    if generation.get("samples") != 5:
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

    aggregation = config["aggregation"]
    vote_fields = {
        "min_valid_samples": 3,
        "min_has_skill_votes": 3,
        "min_no_skill_votes": 4,
        "min_exact_candidate_votes": 3,
        "min_exact_accept_votes": 3,
        "min_family_candidate_votes": 3,
        "hard_match_family_votes": 3,
    }
    for field, expected in vote_fields.items():
        if type(aggregation.get(field)) is not int or aggregation[field] != expected:
            raise ValueError(f"aggregation.{field} must be exactly {expected}")

    hard_match = aggregation.get("hard_match")
    if not isinstance(hard_match, dict):
        raise TypeError("aggregation.hard_match must be an object")
    expected_hard_match_fields = {
        "overlap_metric",
        "length_unit",
        "threshold_base",
        "threshold_step",
        "threshold_cap",
        "comparison_epsilon",
    }
    if set(hard_match) != expected_hard_match_fields:
        raise ValueError(
            "aggregation.hard_match fields must be exactly "
            f"{sorted(expected_hard_match_fields)}"
        )
    if hard_match.get("overlap_metric") != "anchor_character_coverage":
        raise ValueError(
            "aggregation.hard_match.overlap_metric must be "
            "'anchor_character_coverage'"
        )
    if hard_match.get("length_unit") != "word_units":
        raise ValueError("aggregation.hard_match.length_unit must be 'word_units'")
    for field in ("threshold_base", "threshold_step", "threshold_cap"):
        value = hard_match.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise ValueError(f"aggregation.hard_match.{field} must be in [0, 1]")
    if hard_match["threshold_base"] > hard_match["threshold_cap"]:
        raise ValueError("hard-match threshold_base cannot exceed threshold_cap")
    epsilon = hard_match.get("comparison_epsilon")
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or epsilon <= 0:
        raise ValueError("aggregation.hard_match.comparison_epsilon must be positive")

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


def load_runtime_config(path: Path) -> RuntimeConfig:
    config = RuntimeConfig(load_json(path))
    _ = config.credentials
    return config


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


def compatibility_payload(
    *,
    input_path: Path,
    source_input_path: Path | None = None,
    records: list[dict[str, Any]],
    config: dict[str, Any],
    limit: int | None,
    template: str,
) -> dict[str, Any]:
    response_schema = _response_schema(config)
    source_path = (source_input_path or input_path).resolve()
    input_sha256 = sha256_file(source_path)
    return {
        "template_sha256": sha256_json(template),
        "annotation_schema": config["annotation_schema"],
        "consensus_schema": config["consensus_schema"],
        "input_path": str(source_path),
        "input_sha256": input_sha256,
        "prompt_input_path": str(input_path.resolve()),
        "prompt_input_sha256": input_sha256 if source_path == input_path.resolve() else sha256_file(input_path),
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
        "aggregation": config["aggregation"],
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


def load_resume_manifest(paths, compatibility, config):
    if not paths.manifest.is_file():
        raise FileNotFoundError(f"Cannot resume without manifest: {paths.manifest}")
    manifest = require_run(load_json(paths.manifest), "self_annotation")
    if manifest.get("run_id") != paths.root.name or manifest.get("run_kind") == "offline_reaggregation":
        raise ValueError("Expected the original self-annotation run. Use a new run-id.")
    if manifest["template_sha256"] != compatibility["template_sha256"]:
        raise ValueError("Prompt template changed. Use a new run-id.")
    if manifest["prompts_sha256"] != compatibility["prompt_input_sha256"]:
        raise ValueError("Frozen prompts changed. Use a new run-id.")
    if manifest.get("compatibility") != compatibility:
        raise ValueError("Resume configuration does not match the existing run manifest")
    require_resume_provider(manifest, config)
    return manifest


def _mark_resumed(paths, manifest):
    manifest["status"] = "running"
    manifest["resumed_at"] = utc_now()
    atomic_write_json(paths.manifest, manifest)
    return manifest


def create_or_validate_manifest(
    paths: SelfAnnotationRunPaths,
    *,
    run_id: str,
    compatibility: dict[str, Any],
    config: dict[str, Any],
    base_url: str | None,
    resume: bool,
) -> dict[str, Any]:
    if resume:
        return _mark_resumed(paths, load_resume_manifest(paths, compatibility, config))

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
        "template_sha256": compatibility["template_sha256"],
        "prompts_sha256": compatibility["prompt_input_sha256"],
        "run_id": run_id,
        "status": "running",
        "created_at": utc_now(),
        "provider": {
            "name": config["provider"]["name"],
            "base_url": base_url,
            "api_key": "<configured>",
        },
        "compatibility": compatibility,
    }
    apply_resolved_provider(manifest, config, name=config["provider"]["name"])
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
        return {
            "sample_index": sample_index,
            "status": "failed",
            "content": None,
            "finish_reason": None,
            "latency_ms": None,
            "attempts": error.attempts,
            "response_id": None,
            "response_format": client.settings.response_format,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "error": {
                "type": error.__class__.__name__,
                "message": str(error),
                "retriable": error.retriable,
            },
        }


def generate_responses_per_query_multiquery(
    client: QwenClient,
    query: dict[str, Any],
    generation: dict[str, Any],
) -> dict[str, Any]:
    samples = [
        generate_response_per_query(client, query, generation, sample_index=sample_index)
        for sample_index in range(int(generation["samples"]))
    ]
    success_count = sum(sample["status"] == "ok" for sample in samples)
    if success_count == len(samples):
        status = "complete"
    elif success_count == 0:
        status = "failed"
    else:
        status = "partial_failed"
    return {
        "idx": query["idx"],
        "sentence": query["sentence"],
        "prompt": query["prompt"],
        "model": client.settings.chat_model,
        "status": status,
        "created_at": utc_now(),
        "samples": samples,
    }


def load_latest_query_records(path: Path) -> dict[int, dict[str, Any]]:
    latest: dict[int, dict[str, Any]] = {}
    for record in read_jsonl(path):
        idx = record.get("idx")
        if isinstance(idx, int) and not isinstance(idx, bool):
            latest[idx] = record
    return latest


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


def _pending_queries(records, latest):
    return [q for q in records if latest.get(q["idx"], {}).get("status") != "complete"]


class _SentenceClient(MeasuredClient):
    """Measure each sequential sample while preserving the sampler's model settings."""

    @property
    def settings(self):
        return self.client.settings

    def chat(self, *args, **kwargs):
        self.stage = f"sample_{len(self.latencies)}"
        return super().chat(*args, **kwargs)


def _sample_pending(get_client, pending, generation, response_path, latest, fail_fast, performance):
    """Dispatch whole sentences. Only the calling thread writes or advances checkpoints."""
    remaining = iter(pending)
    failed_idx = None
    clean = True
    logger.info("Workers=%s pending=%s", performance.workers, len(pending))

    def prepare():
        # On fail-fast, drain already dispatched sentences before raising.
        if failed_idx is not None:
            return None
        query = next(remaining, None)
        if query is None:
            return None
        logger.info("Query idx=%s requesting...", query["idx"])
        return query["idx"], query

    def request(query):
        client = _SentenceClient(get_client())
        return generate_responses_per_query_multiquery(client, query, generation), client

    def publish(idx, outcome, active):
        nonlocal failed_idx, clean
        if not clean:  # Never append past an interrupted write during shutdown.
            return
        record, client = outcome
        clean = False
        append_jsonl(response_path, record)
        latest[idx] = record
        clean = True
        complete = record["status"] == "complete"
        performance.record("complete" if complete else "request_error", client)
        if fail_fast and not complete and failed_idx is None:
            failed_idx = idx
        if active is not None:
            logger.info("idx=%s status=%s %s", idx, record["status"],
                        performance.progress(len(pending), active))

    run_ready_requests(performance.workers, prepare, request, publish,
                       pool_factory=ThreadPoolExecutor, thread_name="self-annotator")
    if failed_idx is not None:
        raise RuntimeError(f"Qwen sampling failed for idx={failed_idx}")


def generate_responses_batch(
    client: QwenClient,
    records: list[dict[str, Any]],
    generation: dict[str, Any],
    response_path: Path,
    *,
    resume: bool,
    fail_fast: bool,
) -> dict[str, Any]:
    latest = load_latest_query_records(response_path) if resume else {}
    # The caller owns this single client. Only the online runner creates worker clients.
    _sample_pending(lambda: client, _pending_queries(records, latest), generation,
                    response_path, latest, fail_fast, Performance(1))
    return summarize_responses(latest, len(records))


def sample_run(paths: SelfAnnotationRunPaths, config: RuntimeConfig, records, compatibility,
               *, previous, fail_fast, workers=1):
    """Commit raw replies and pass the same latest-by-idx records to postprocessing."""
    response_path = paths.raw / "responses.jsonl"
    latest = load_latest_query_records(response_path) if previous is not None else {}
    pending = _pending_queries(records, latest)
    performance = Performance(workers)
    api_key, base_url = config.credentials if pending else ("", None)
    if previous is None:
        manifest = create_or_validate_manifest(
            paths, run_id=paths.root.name, compatibility=compatibility, config=config,
            base_url=base_url, resume=False,
        )
    else:
        manifest = _mark_resumed(paths, previous) if pending else previous
    try:
        if pending:
            configure_logging(paths.log)
            try:
                with thread_clients(partial(build_client, config)) as get_client:
                    _sample_pending(get_client, pending, config["generation"], response_path,
                                    latest, fail_fast, performance)
            finally:
                manifest["performance"] = performance.snapshot()
        summary = summarize_responses(latest, len(records))
        atomic_write_json(paths.raw / "summary.json", summary)
        manifest["status"] = "completed_with_errors" if any(
            status != "complete" for status in summary["statuses"]
        ) else "completed"
        manifest["completed_at"] = utc_now()
        manifest["summary"] = summary
        manifest.pop("failed_at", None)
        manifest.pop("error", None)
        atomic_write_json(paths.manifest, manifest)
        logger.info("Finished raw responses: %s", response_path)
        return manifest, latest, {query["idx"] for query in pending}
    except KeyboardInterrupt:
        # The scheduler has drained any safely completed sentences. Resume from raw.
        atomic_write_json(paths.manifest, manifest)
        raise
    except Exception as error:
        manifest["status"] = "failed"
        manifest["failed_at"] = utc_now()
        manifest["error"] = {
            "type": error.__class__.__name__,
            "message": redact_secrets(str(error), [api_key]),
        }
        atomic_write_json(paths.manifest, manifest)
        raise
    finally:
        if pending:
            close_logging()


def add_workers_argument(parser: argparse.ArgumentParser) -> None:
    def positive_count(value: str) -> int:
        count = int(value)
        if count < 1:
            raise argparse.ArgumentTypeError("must be positive")
        return count

    parser.add_argument("--workers", type=positive_count, default=1, metavar="N",
                        help="Maximum concurrent sentences (default: 1).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "self_annotator_qwen.json",
    )
    parser.add_argument("--input", required=True, type=Path, help="Rendered prompt records JSON")
    parser.add_argument("--source-input", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    add_workers_argument(parser)
    args = parser.parse_args()

    config_path = resolve_project_path(PROJECT_ROOT, args.config)
    config = RuntimeConfig(load_json(config_path))
    input_path = resolve_project_path(PROJECT_ROOT, args.input).resolve()
    template = generate_prompts.load_prompt_template(resolve_project_path(PROJECT_ROOT, config["prompt"]["template"]))
    records = validate_prompt_records(load_json(input_path), template, args.limit)
    source_input_path = (
        resolve_project_path(PROJECT_ROOT, args.source_input).resolve()
        if args.source_input is not None
        else input_path
    )
    if not args.resume and source_input_path != input_path:
        validate_source_alignment(source_input_path, records, args.limit)

    run_id = args.run_id
    paths = build_run_paths(config, run_id)
    compatibility = compatibility_payload(
        input_path=input_path,
        source_input_path=source_input_path,
        records=records,
        config=config,
        template=template,
        limit=args.limit,
    )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry-run",
                    "run_id": run_id,
                    "records": len(records),
                    "model": config["model"]["name"],
                    "samples": config["generation"]["samples"],
                    "workers": args.workers,
                    "input_sha256": compatibility["input_sha256"],
                    "response_path": str(paths.raw / "responses.jsonl"),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    if not args.resume and paths.root.exists():
        raise FileExistsError(f"Run ID already exists: {paths.root}. Use --resume or a new run-id.")
    previous = load_resume_manifest(paths, compatibility, config) if args.resume else None
    sample_run(paths, config, records, compatibility, previous=previous,
               fail_fast=args.fail_fast, workers=args.workers)


if __name__ == "__main__":
    main()
