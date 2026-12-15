"""Shared result artifacts and resume helpers for inference runners."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from common.io_utils import atomic_write_json, atomic_write_jsonl, utc_now


RESULT_FILE_NAMES = (
    "predictions.jsonl", "prompts.jsonl", "statuses.jsonl", "process.jsonl"
)
RESUME_COMPATIBILITY_FIELDS = (
    "parser_version", "model", "generation", "retrieval", "limit",
)


def latest_attempts(
    attempt_path: Path, expected: set[int]
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    """Load the permanent attempt log, repairing only its unterminated tail.

    Interrupted JSONL writes can end in a complete object without a newline. Preserve
    that attempt and add its separator before any new results can be appended.
    """
    latest: dict[int, dict[str, Any]] = {}
    attempts: list[dict[str, Any]] = []
    if not attempt_path.exists():
        return latest, attempts

    tail_start = None
    with attempt_path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            terminated = line.endswith(b"\n")
            try:
                attempt = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                if terminated:
                    raise ValueError(f"Invalid JSONL at {attempt_path}:{number}: {error}") from error
                # A killed writer may have stopped within a UTF-8 character.
                tail_start = stream.tell() - len(line)
                break
            if not isinstance(attempt, dict):
                raise ValueError(f"Invalid attempt at {attempt_path}:{number}")
            idx = attempt.get("idx")
            if type(idx) is not int or idx not in expected:
                raise ValueError(f"Attempt record has unexpected idx: {idx!r}")
            status = attempt.get("status")
            prediction = attempt.get("prediction")
            if (status not in ("complete", "format_error", "request_error")
                    or not isinstance(attempt.get("responses"), dict)
                    or not isinstance(attempt.get("parsed"), dict)
                    or not {"prediction", "error"} <= attempt.keys()
                    or (status == "complete" and not isinstance(prediction, dict))
                    or (status != "complete" and prediction is not None)):
                raise ValueError(f"Invalid attempt at {attempt_path}:{number} idx={idx}")
            latest[idx] = attempt
            attempts.append(attempt)
            if not terminated:
                tail_start = stream.tell()
        end = stream.tell()

    if tail_start is not None:
        with attempt_path.open("r+b") as stream:
            if stream.seek(0, os.SEEK_END) != end:
                raise ValueError(f"Attempt log changed during recovery: {attempt_path}")
            if tail_start == end:
                stream.write(b"\n")
            else:
                stream.truncate(tail_start)
            stream.flush()
            os.fsync(stream.fileno())
    return latest, attempts


def same_resume_settings(saved: Any, current: dict[str, Any]) -> bool:
    return (
        isinstance(saved, dict)
        and all(field in saved for field in RESUME_COMPATIBILITY_FIELDS)
        and all(saved[field] == current[field] for field in RESUME_COMPATIBILITY_FIELDS)
    )


def split_result_records(
    records: list[dict[str, Any]], *,
    created_at_by_idx: dict[int, str | None] | None = None,
    required_fields: set[str] | None = None,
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
    } if required_fields is None else required_fields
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


def write_split_result_files(
    root: Path, records: list[dict[str, Any]], *,
    created_at_by_idx: dict[int, str | None] | None = None,
    required_fields: set[str] | None = None,
    process_extra_fields: tuple[str, ...] = (),
) -> None:
    split = split_result_records(
        records, created_at_by_idx=created_at_by_idx,
        required_fields=required_fields, process_extra_fields=process_extra_fields,
    )
    for name, rows in split.items():
        atomic_write_jsonl(root / name, rows)


def write_result_artifacts(
    root: Path, records: list[dict[str, Any]], attempts: list[dict[str, Any]],
    latest: dict[int, dict[str, Any]], *,
    required_fields: set[str] | None = None,
    process_extra_fields: tuple[str, ...] = (),
) -> dict[str, Any]:
    statuses: dict[str, int] = {}
    for record in records:
        status = record["status"]
        statuses[status] = statuses.get(status, 0) + 1
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    successful_calls = 0
    for attempt in attempts:
        for response in attempt.get("responses", {}).values():
            if response is None:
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
    write_split_result_files(
        root, records,
        created_at_by_idx={idx: attempt.get("created_at")
                           for idx, attempt in latest.items()},
        required_fields=required_fields, process_extra_fields=process_extra_fields,
    )
    atomic_write_json(root / "summary.json", summary)
    return summary
