"""Shared result artifacts and resume helpers for inference runners."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from common.io_utils import atomic_write_json, sha256_json, utc_now
from common.skill_spans import canonical_prediction, parse_stage3_with_annotation
from common.run_contract import STAGES, checked_checkpoint, publish_result, published_prompt_hashes, track_attempts


RESULT_FILE_NAMES = (
    "predictions.jsonl", "prompts.jsonl", "statuses.jsonl", "process.jsonl"
)
RESUME_COMPATIBILITY_FIELDS = (
    "parser_version", "model", "generation", "retrieval", "limit",
)


def attempt_identity(manifest, prompt):
    return {"run_id": manifest["run_id"], "branch": manifest["branch"],
            "prompt_sha256": sha256_json(prompt)}


def _validate_attempt(attempt, prompt, manifest):
    """Verify the published prediction and the exact dynamic message, including failed calls."""
    status = attempt.get("status")
    fields = {"idx", "created_at", "run_id", "branch", "prompt_sha256", "status",
              "responses", "parsed", "prediction", "error"}
    branch = manifest["branch"]
    if branch == "helpfulness":
        fields.add("stage3_prompt")
    try:
        checked_checkpoint(attempt, manifest["config_sha256"])
        if set(attempt) != fields or status not in ("complete", "format_error", "request_error"):
            raise ValueError("Unexpected attempt fields or status")
        responses, parsed = attempt["responses"], attempt["parsed"]
        if not isinstance(responses, dict) or not isinstance(parsed, dict):
            raise ValueError("Missing stage responses")
        if status == "complete":
            prediction, audit, _ = parse_stage3_with_annotation(responses["stage3"]["content"], prompt["sentence"])
            canonical_prediction(prompt["sentence"], attempt["prediction"])
            if (attempt["error"] is not None or attempt["prediction"] != prediction
                    or parsed["stage3"] != {**prediction, "reconstruction": audit}):
                raise ValueError("Prediction does not match Stage 3")
        elif attempt["prediction"] is not None or not isinstance(attempt["error"], dict):
            raise ValueError("Invalid failed attempt")
        if branch == "helpfulness" and (status == "complete" or attempt["error"].get("stage") == "stage3"):
            from helpfulness_inference.core import build_stage3_prompt, parse_stage2
            ratings = parse_stage2(responses["stage2"]["content"], prompt["example_id_map"])
            actual = build_stage3_prompt(prompt, prompt["retrieval"], ratings)
            if parsed["stage2"] != ratings or attempt["stage3_prompt"] != actual:
                raise ValueError("Stage 3 prompt changed")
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
    attempts: list[dict[str, Any]] = []
    if not attempt_path.exists():
        track_attempts(manifest, "inference", prompts, attempts, latest, restoring=True)
        return latest, attempts

    expected = {row["idx"]: row for row in prompts}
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
            identity = attempt_identity(manifest, expected[idx])
            if any(attempt.get(k) != v for k, v in identity.items()):
                raise ValueError(f"Attempt for another run or prompt idx={idx}. Use a new run-id.")
            _validate_attempt(attempt, expected[idx], manifest)
            if latest.get(idx, {}).get("status") == "complete":
                raise ValueError(f"Invalid attempt after completed query idx={idx}")
            latest[idx] = attempt
            attempts.append(attempt)
            if not terminated:
                tail_start = stream.tell()
        end = stream.tell()

    track_attempts(manifest, "inference", prompts, attempts, latest, restoring=True)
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
        status = attempt["status"] if attempt else "pending"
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
    if helpfulness:
        manifest["published_prompt_hashes"] = published_prompt_hashes(records)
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
    split = split_result_records(
        records, created_at_by_idx={idx: a["created_at"] for idx, a in latest.items()},
        process_extra_fields=("example_id_map", "retrieval_source", "ranking_version") if helpfulness else (),
    )
    for name, rows in split.items():
        publish_result(root, manifest, name, rows)
    atomic_write_json(root / "summary.json", summary)
    return summary
