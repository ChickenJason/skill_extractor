"""Deterministic JSON, JSONL, hashing, and configuration helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import sleep
from typing import Any, Callable, Iterable

from common.inline_spans import CLOSE_TAG, OPEN_TAG


ENVIRONMENT_REFERENCE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
SAFE_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class MissingEnvironmentVariable(ValueError):
    """Raised when a required ${NAME} configuration value is unavailable."""


@dataclass(frozen=True)
class SelfAnnotationRunPaths:
    """Canonical directories and metadata files for one self-annotation run."""

    root: Path
    prompts: Path
    raw: Path
    parsed: Path
    aggregated: Path
    selected: Path
    manifest: Path
    log: Path


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class SentenceRecordErrors:
    """Keep the diagnostics of each dataset entry point while sharing its validation."""
    root: str = "Dataset root must be a JSON list"
    item: str = "record[{position}] must be a JSON object"
    missing: str | None = "record[{position}] must contain idx and sentence"
    invalid_idx: str = "record[{position}].idx must be an integer"
    idx_error: type[TypeError | ValueError] = TypeError
    duplicate: str = "Duplicate idx: {idx}"
    sentence: str = "record[{position}].sentence must be non-empty"


def validate_sentence_records(
    value: Any, *, sort_by_idx: bool = False, forbid_extra_fields: bool = False,
    forbid_inline_tags: bool = False, errors: SentenceRecordErrors = SentenceRecordErrors(),
) -> list[dict[str, Any]]:
    """Validate sentence identities and discard all fields other than idx and sentence."""
    if not isinstance(value, list):
        raise TypeError(errors.root)
    records = []
    seen = set()
    for position, item in enumerate(value):
        if not isinstance(item, dict):
            raise TypeError(errors.item.format(position=position))
        if errors.missing and not {"idx", "sentence"} <= item.keys():
            raise ValueError(errors.missing.format(position=position))
        if forbid_extra_fields and item.keys() - {"idx", "sentence"}:
            raise ValueError(f"record[{position}] must contain only idx and sentence")
        idx, sentence = item.get("idx"), item.get("sentence")
        if type(idx) is not int:
            raise errors.idx_error(errors.invalid_idx.format(position=position, idx=idx))
        if idx in seen:
            raise ValueError(errors.duplicate.format(position=position, idx=idx))
        if not isinstance(sentence, str) or not sentence.strip():
            raise ValueError(errors.sentence.format(position=position))
        if forbid_inline_tags and (OPEN_TAG in sentence or CLOSE_TAG in sentence):
            raise ValueError(f"record[{position}].sentence contains a reserved inline tag")
        seen.add(idx)
        records.append({"idx": idx, "sentence": sentence})
    if sort_by_idx:
        records.sort(key=lambda row: row["idx"])
    return records


def approximately_equal(left: Any, right: Any, *, allow_int_float: bool = False) -> bool:
    """Compare JSON metadata recursively, allowing only absolute floating-point drift."""
    if type(left) is not type(right) and not (
        allow_int_float and type(left) in (int, float) and type(right) in (int, float)
    ):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            approximately_equal(left[key], right[key], allow_int_float=allow_int_float)
            for key in left
        )
    if isinstance(left, list):
        return len(left) == len(right) and all(
            approximately_equal(a, b, allow_int_float=allow_int_float) for a, b in zip(left, right)
        )
    if isinstance(left, float) or isinstance(right, float):
        return math.isfinite(left) and math.isfinite(right) and math.isclose(
            left, right, rel_tol=0.0, abs_tol=1e-12,
        )
    return left == right


def unique_fields(pairs, *, label="configuration key"):
    """Reject duplicate JSON keys before a later value can silently replace an earlier one."""
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate {label}: {key}")
        result[key] = value
    return result


def indexed(rows: Any, label: str) -> dict[int, dict[str, Any]]:
    require(isinstance(rows, list), f"{label}: expected an array")
    result = {}
    for row in rows:
        require(isinstance(row, dict) and type(row.get("idx")) is int,
                f"{label}: invalid record/idx")
        require(row["idx"] not in result, f"{label}: duplicate idx={row['idx']}")
        result[row["idx"]] = row
    return result


def required_jsonl(root: Path, name: str) -> dict[int, dict[str, Any]]:
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"Required source file is missing: {path}")
    return indexed(read_jsonl(path), str(path))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {error}") from error
            if not isinstance(value, dict):
                raise TypeError(f"JSONL record at {path}:{line_number} must be an object")
            records.append(value)
    return records


def read_recoverable_jsonl(
    path: Path,
    validate: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], Callable[[], None]]:
    """Read an append-only JSONL log and return a deferred tail-repair callback.

    Committed (newline-terminated) records must parse and pass `validate`.
    An unterminated final line is kept (and later given a newline) if it is a
    valid complete JSON object passing `validate`, or truncated if torn mid-write.
    No disk mutation occurs until the caller invokes the returned repair callback.
    """
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records, lambda: None

    tail_start: int | None = None
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                if not line.endswith(b"\n"):
                    tail_start = stream.tell() - len(line)
                    break
                continue
            terminated = line.endswith(b"\n")
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                if terminated:
                    raise ValueError(f"Invalid JSONL at {path}:{number}: {error}") from error
                tail_start = stream.tell() - len(line)
                break
            if not isinstance(row, dict):
                if terminated:
                    raise ValueError(f"Invalid JSONL object at {path}:{number}")
                tail_start = stream.tell() - len(line)
                break
            if validate is not None:
                validate(row)
            records.append(row)
            if not terminated:
                tail_start = stream.tell()
        end = stream.tell()

    def repair() -> None:
        if tail_start is None:
            return
        with path.open("r+b") as stream:
            if stream.seek(0, os.SEEK_END) != end:
                raise ValueError(f"Log changed during recovery: {path}")
            if tail_start == end:
                stream.write(b"\n")
            else:
                stream.truncate(tail_start)
            stream.flush()
            os.fsync(stream.fileno())

    return records, repair


def _replace_with_retry(source: Path, target: Path) -> None:
    """A Windows reader can briefly block replacement of an otherwise writable file."""
    for delay in (0.05, 0.1, 0.2, 0.4, 0.8):
        try:
            os.replace(source, target)
            return
        except OSError as error:
            # Access denied, sharing violation, or lock violation on Windows.
            if getattr(error, "winerror", None) not in (5, 32, 33):
                raise
            sleep(delay)
    os.replace(source, target)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def atomic_write_json(path: Path, value: Any) -> None:
    _atomic_write(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _jsonl_text(records):
    return "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in records)


def jsonl_sha256(records):
    return hashlib.sha256(_jsonl_text(records).encode("utf-8")).hexdigest()


def atomic_write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    _atomic_write(path, _jsonl_text(records))


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def expand_environment_references(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: expand_environment_references(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_environment_references(item) for item in value]
    if not isinstance(value, str):
        return value

    match = ENVIRONMENT_REFERENCE.fullmatch(value)
    if not match:
        return value
    name = match.group(1)
    resolved = os.getenv(name)
    if not resolved:
        raise MissingEnvironmentVariable(f"Required environment variable is not set: {name}")
    return resolved


def redact_secrets(value: Any, secrets: Iterable[str]) -> Any:
    secret_values = [secret for secret in secrets if secret]
    if isinstance(value, dict):
        return {key: redact_secrets(item, secret_values) for key, item in value.items()}
    if isinstance(value, list):
        return [redact_secrets(item, secret_values) for item in value]
    if isinstance(value, str):
        redacted = value
        for secret in secret_values:
            redacted = redacted.replace(secret, "<redacted>")
        return redacted
    return value


def validate_run_id(value: str) -> str:
    if not SAFE_RUN_ID.fullmatch(value):
        raise ValueError(
            "run-id must start with a letter or digit and contain only letters, "
            "digits, dots, underscores, or hyphens"
        )
    return value


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def resolve_project_path(project_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def build_self_annotation_run_paths(
    project_root: Path,
    output_config: dict[str, Any],
    run_id: str,
) -> SelfAnnotationRunPaths:
    """Build the run-first output layout from the configured runs root."""

    runs_root = output_config.get("runs_root")
    if not isinstance(runs_root, str) or not runs_root.strip():
        raise ValueError("output.runs_root must be a non-empty string")
    root = resolve_project_path(project_root, runs_root) / validate_run_id(run_id)
    return SelfAnnotationRunPaths(
        root=root,
        prompts=root / "prompts",
        raw=root / "raw",
        parsed=root / "parsed",
        aggregated=root / "aggregated",
        selected=root / "selected",
        manifest=root / "manifest.json",
        log=root / "run.log",
    )
