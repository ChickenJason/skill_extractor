"""Shared result artifacts and resume helpers for inference runners."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from common.io_utils import (
    atomic_write_json, load_json, read_jsonl, read_recoverable_jsonl, sha256_json, utc_now,
)
from common.skill_spans import canonical_prediction, parse_stage3_with_annotation
from common.initial_assessment import validate_initial_response
from common.run_contract import STAGES, checked_checkpoint, publish_result, track_attempts


RESULT_FILE_NAMES = (
    "predictions.jsonl", "prompts.jsonl", "statuses.jsonl", "process.jsonl"
)
RESUME_SETTINGS_FIELDS = (
    "model", "generation", "stage1_max_tokens", "retrieval", "limit", "upstream", "prompt_schema",
)


def attempt_identity(manifest):
    return {"run_id": manifest["run_id"], "branch": manifest["branch"]}


def _validate_attempt(attempt, prompt, manifest):
    """Verify the published prediction and the saved Stage 2 ratings."""
    status = attempt.get("status")
    fields = {"idx", "created_at", "run_id", "branch", "status",
              "responses", "parsed", "prediction", "error"}
    branch = manifest["branch"]
    if branch == "helpfulness":
        fields.add("stage3_prompt")
    try:
        checked_checkpoint(attempt, manifest["config_sha256"])
        if "query_update_sha256" in prompt:
            fields.add("query_update_sha256")
            if attempt.get("query_update_sha256") != prompt["query_update_sha256"]:
                raise ValueError("Attempt differs from the resumed annotation")
        if set(attempt) != fields or status not in ("complete", "format_error", "request_error"):
            raise ValueError("Unexpected attempt fields or status")
        responses, parsed = attempt["responses"], attempt["parsed"]
        if (not isinstance(responses, dict) or not isinstance(parsed, dict)
                or set(responses) != set(STAGES) or set(parsed) != set(STAGES)):
            raise ValueError("Missing stage responses")
        validate_initial_response(prompt, attempt)
        if status == "complete":
            prediction, audit, _ = parse_stage3_with_annotation(responses["stage3"]["content"], prompt["sentence"])
            canonical_prediction(prompt["sentence"], attempt["prediction"])
            if (attempt["error"] is not None or attempt["prediction"] != prediction
                    or parsed["stage3"] != {**prediction, "reconstruction": audit}):
                raise ValueError("Prediction does not match Stage 3")
        elif attempt["prediction"] is not None or not isinstance(attempt["error"], dict):
            raise ValueError("Invalid failed attempt")
        if branch == "helpfulness" and (status == "complete" or attempt["error"].get("stage") == "stage3"):
            from helpfulness_inference.core import parse_stage2, validate_reason_limit
            validate_reason_limit(prompt)
            ratings = parse_stage2(responses["stage2"]["content"], prompt["example_id_map"])
            if parsed["stage2"] != ratings:
                raise ValueError("Saved ratings do not match Stage 2")
            if not isinstance(attempt["stage3_prompt"], str) or not attempt["stage3_prompt"].strip():
                raise ValueError("Missing Stage 3 prompt")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid attempt idx={prompt['idx']}: {error}. Use a new run-id.") from error


def latest_attempts(
    attempt_path: Path, prompts: list[dict[str, Any]], manifest: dict[str, Any]
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    """Load the permanent attempt log, repairing only its unterminated tail.

    Interrupted JSONL writes can end in a complete object without a newline. Preserve
    that attempt and add its separator before any new results can be appended.
    """
    latest: dict[int, dict[str, Any]] = {}
    if not attempt_path.exists():
        track_attempts(manifest, "inference", prompts, [], latest, restoring=True)
        return latest, []

    expected = {row["idx"]: row for row in prompts}

    def validate(attempt: dict[str, Any]) -> None:
        idx = attempt.get("idx")
        if type(idx) is not int or idx not in expected:
            raise ValueError(f"Attempt record has unexpected idx: {idx!r}")
        identity = attempt_identity(manifest)
        if any(attempt.get(k) != v for k, v in identity.items()):
            raise ValueError(f"Attempt for another run or branch idx={idx}. Use a new run-id.")
        _validate_attempt(attempt, expected[idx], manifest)
        if latest.get(idx, {}).get("status") == "complete":
            raise ValueError(f"Invalid attempt after completed query idx={idx}")
        latest[idx] = attempt

    attempts, repair = read_recoverable_jsonl(attempt_path, validate)
    track_attempts(manifest, "inference", prompts, attempts, latest, restoring=True)
    repair()
    return latest, attempts


def same_resume_settings(saved: Any, current: dict[str, Any]) -> bool:
    return (
        isinstance(saved, dict)
        and all(field in saved for field in RESUME_SETTINGS_FIELDS)
        and all(saved[field] == current[field] for field in RESUME_SETTINGS_FIELDS)
    )


def outputs_intact(root: Path, manifest: dict[str, Any], expected_queries: int) -> bool:
    """Check whether a completed run's projections and summary already match its manifest."""
    if manifest.get("status") != "completed":
        return False
    hashes = manifest.get("results_sha256")
    summary = manifest.get("summary")
    summary_path = root / "summary.json"
    checked_files = set(RESULT_FILE_NAMES) - {"prompts.jsonl"}
    if (not isinstance(hashes, dict) or set(hashes) != checked_files
            or not (root / "prompts.jsonl").is_file()
            or not isinstance(summary, dict) or not summary_path.is_file()):
        return False
    try:
        if load_json(summary_path) != summary:
            return False
        if not finished(summary.get("statuses", {}), expected_queries):
            return False
        for name in checked_files:
            path = root / name
            if not path.is_file() or sha256_json(read_jsonl(path)) != hashes[name]:
                return False
    except (OSError, ValueError, TypeError):
        return False
    return True


def finished(statuses, expected_queries):
    return statuses.get("complete", 0) + statuses.get("skipped_abstained", 0) == expected_queries


def split_result_records(
    records: list[dict[str, Any]], *,
    created_at_by_idx: dict[int, str | None] | None = None,
    process_extra_fields: tuple[str, ...] = (),
) -> dict[str, list[dict[str, Any]]]:
    """Partition current query results into four idx-aligned JSONL datasets."""

    split: dict[str, list[dict[str, Any]]] = {
        name: [] for name in RESULT_FILE_NAMES
    }
    seen: set[int] = set()
    required = {
        "idx", "sentence", "prediction", "prompts", "status", "error",
        "retrieval", "responses", "parsed",
        *process_extra_fields,
    }
    for record in records:
        if not isinstance(record, dict):
            raise TypeError("Result record must be an object")
        missing = required - set(record)
        if missing:
            raise ValueError(f"Result record is missing fields: {sorted(missing)}")
        idx = record["idx"]
        if type(idx) is not int:
            raise ValueError(f"Result record has invalid idx: {idx!r}")
        if idx in seen:
            raise ValueError(f"Result records contain duplicate idx: {idx}")
        seen.add(idx)
    for record in sorted(records, key=lambda item: item["idx"]):
        idx = record["idx"]
        created_at = record.get("created_at")
        if created_at_by_idx is not None and idx in created_at_by_idx:
            created_at = created_at_by_idx[idx]
        split["predictions.jsonl"].append({
            "idx": idx, "sentence": record["sentence"],
            "prediction": record["prediction"],
        })
        split["prompts.jsonl"].append({
            "idx": idx, "prompts": record["prompts"],
        })
        split["statuses.jsonl"].append({
            "idx": idx, "status": record["status"], "error": record["error"],
        })
        split["process.jsonl"].append({
            "idx": idx,
            "retrieval": record["retrieval"], "responses": record["responses"],
            "parsed": record["parsed"], "created_at": created_at,
            **{field: record[field] for field in process_extra_fields},
        })
    return split


def write_result_artifacts(root, prompts, attempts, latest, *, manifest):
    """Project the latest attempt into the same four files for both branches."""
    track_attempts(manifest, "inference", prompts, attempts, latest)
    helpfulness = manifest["branch"] == "helpfulness"
    records, statuses = [], {}
    for prompt in prompts:
        attempt = latest.get(prompt["idx"])
        skipped = prompt.get("query_decision", {}).get("status") == "abstained"
        status = attempt["status"] if attempt else ("skipped_abstained" if skipped else "pending")
        row = {
            **prompt, "status": status,
            "responses": attempt["responses"] if attempt else dict.fromkeys(STAGES),
            "parsed": attempt["parsed"] if attempt else dict.fromkeys(STAGES),
            "prediction": attempt["prediction"] if attempt else None,
            "error": attempt["error"] if attempt else None,
        }
        if helpfulness:
            row["prompts"] = {**prompt["prompts"], "stage3": attempt["stage3_prompt"] if attempt else None}
        records.append(row)
        statuses[status] = statuses.get(status, 0) + 1
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    successful_calls = 0
    for attempt in attempts:
        for stage, response in attempt.get("responses", {}).items():
            if response is None or (stage == "stage1" and response.get("source") != "adjudication"):
                continue
            successful_calls += 1
            for field in usage:
                usage[field] += int(response.get("usage", {}).get(field, 0) or 0)
    summary = {
        "updated_at": utc_now(),
        "expected_queries": len(records),
        "statuses": statuses,
        "attempt_records": len(attempts),
        "successful_stage_calls": successful_calls,
        "usage_all_attempts": usage,
    }
    split = split_result_records(
        records, created_at_by_idx={idx: a["created_at"] for idx, a in latest.items()},
        process_extra_fields=("example_id_map", "retrieval_source", "ranking_version") if helpfulness else (),
    )
    # Prompts are exported for inspection and downstream use, not as a checksum.
    for name, rows in split.items():
        publish_result(root, manifest, name, rows)
    atomic_write_json(root / "summary.json", summary)
    return summary
