"""Embed an idx/sentence JSON dataset and write an indexed pickle."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.io_utils import load_json, resolve_project_path  # noqa: E402
from embedding.context_embedding import MAX_BATCH_SIZE, create_client, embed_texts  # noqa: E402
from embedding.pickle_io import atomic_write_pickle  # noqa: E402


def validate_records(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise TypeError("Dataset root must be a JSON list")

    records: list[dict[str, Any]] = []
    seen: set[int] = set()
    for position, item in enumerate(value):
        if not isinstance(item, dict):
            raise TypeError(f"record[{position}] must be a JSON object")
        if "idx" not in item or "sentence" not in item:
            raise ValueError(f"record[{position}] must contain idx and sentence")
        idx = item["idx"]
        sentence = item["sentence"]
        if type(idx) is not int:
            raise TypeError(f"record[{position}].idx must be an integer")
        if idx in seen:
            raise ValueError(f"Duplicate idx: {idx}")
        if not isinstance(sentence, str) or not sentence.strip():
            raise ValueError(f"record[{position}].sentence must be non-empty")
        seen.add(idx)
        records.append({"idx": idx, "sentence": sentence})
    return sorted(records, key=lambda record: record["idx"])


def run(input_path: Path, output_path: Path, *, client: Any | None = None) -> int:
    """Write complete embeddings atomically; return the number of sentences."""

    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must differ")
    if output_path.suffix.lower() != ".pkl":
        raise ValueError("Output path must have a .pkl extension")
    records = validate_records(load_json(input_path))
    sdk = (client if client is not None else create_client()) if records else None
    results: dict[int, list[float]] = {}
    for start in range(0, len(records), MAX_BATCH_SIZE):
        batch = records[start : start + MAX_BATCH_SIZE]
        vectors = embed_texts([record["sentence"] for record in batch], client=sdk)
        results.update((record["idx"], vector) for record, vector in zip(batch, vectors))
    atomic_write_pickle(output_path, results)
    return len(results)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSON array containing idx and sentence")
    parser.add_argument("--output", help="Output PKL path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_path = resolve_project_path(PROJECT_ROOT, args.input).resolve()
    output_path = (
        resolve_project_path(PROJECT_ROOT, args.output).resolve()
        if args.output
        else PROJECT_ROOT / "output" / "context_embeddings" / f"{input_path.stem}.pkl"
    )
    try:
        count = run(input_path, output_path)
    except Exception as error:
        print(f"Embedding failed: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {count} embeddings to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
