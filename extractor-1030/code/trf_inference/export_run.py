"""Export a legacy combined TRF run into four query-level JSONL files offline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.io_utils import read_jsonl, validate_run_id  # noqa: E402
from trf_inference.runner import RESULT_FILE_NAMES, write_split_result_files  # noqa: E402


def export_run(run_id: str) -> dict[str, Any]:
    root = PROJECT_ROOT / "output" / "trf_inference" / validate_run_id(run_id)
    source = root / "results.jsonl"
    if not source.is_file():
        raise FileNotFoundError(f"Legacy results file does not exist: {source}")
    records = read_jsonl(source)
    if not records:
        raise ValueError(f"Legacy results file is empty: {source}")

    created_at_by_idx: dict[int, str | None] = {}
    for attempt in read_jsonl(root / "attempts.jsonl"):
        idx = attempt.get("idx")
        if type(idx) is not int:
            raise ValueError(f"Attempt record has invalid idx: {idx!r}")
        created_at_by_idx[idx] = attempt.get("created_at")
    write_split_result_files(
        root, records, created_at_by_idx=created_at_by_idx, refuse_mismatch=True
    )
    return {"run_root": str(root), "records": len(records), "files": list(RESULT_FILE_NAMES)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(export_run(args.run_id), ensure_ascii=False, indent=2))
    except (FileNotFoundError, ValueError, TypeError, FileExistsError) as error:
        print(f"TRF export failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
