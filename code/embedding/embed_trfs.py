"""Embed ranked TRF words from a TRF JSON file and write a pickle."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.provenance import check_origin
from common.io_utils import atomic_write_json, require, sha256_file, sha256_json
from embedding.context_embedding import DIMENSIONS, MODEL
from common.run_contract import RUN_SCHEMA  # noqa: E402
from common.io_utils import load_json, resolve_project_path  # noqa: E402
from embedding.context_embedding import MAX_BATCH_SIZE, create_client, embed_texts  # noqa: E402
from embedding.pickle_io import atomic_write_pickle  # noqa: E402


def validate_trfs(value: Any) -> list[str]:
    if not isinstance(value, dict) or not isinstance(value.get("trfs"), list):
        raise TypeError("TRF input must contain a trfs array")
    if value.get("schema_version") != RUN_SCHEMA or value.get("mode") != "trf":
        raise ValueError("Expected a current TRF file. Run extract_trf with a new run-id.")
    ranked: list[tuple[int, str]] = []
    seen_ranks: set[int] = set()
    seen_words: set[str] = set()
    for position, item in enumerate(value["trfs"]):
        if not isinstance(item, dict):
            raise TypeError(f"trfs[{position}] must be an object")
        rank, word = item.get("rank"), item.get("word")
        if type(rank) is not int or rank < 1 or rank in seen_ranks:
            raise ValueError(f"trfs[{position}].rank must be a unique positive integer")
        if not isinstance(word, str) or not word.strip() or word in seen_words:
            raise ValueError(f"trfs[{position}].word must be a unique non-empty string")
        seen_ranks.add(rank)
        seen_words.add(word)
        ranked.append((rank, word))
    ranked.sort()
    if [rank for rank, _ in ranked] != list(range(1, len(ranked) + 1)):
        raise ValueError("TRF ranks must be consecutive, starting at 1")
    check_origin(value.get("annotation"))
    return [word for _, word in ranked]


def vector_metadata(path, words, dimension):
    return {"words_sha256": sha256_json(sorted(words)), "model": MODEL, "dimension": dimension,
            "preprocessing": "literal-word-v1", "vectors_sha256": sha256_file(path)}


def metadata_path(path):
    return path.with_suffix(path.suffix + ".meta.json")


def verify_vectors(path, words, dimension):
    metadata = load_json(metadata_path(path))
    require(sha256_json(metadata) == sha256_json(vector_metadata(path, words, dimension)),
            "TRF vector provenance differs")
    return metadata


def run(input_path: Path, output_path: Path, *, client: Any | None = None) -> int:
    """Write a rank-ordered word-to-vector mapping after all requests succeed."""

    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must differ")
    if output_path.suffix.lower() != ".pkl":
        raise ValueError("Output path must have a .pkl extension")
    words = validate_trfs(load_json(input_path))
    sdk = (client if client is not None else create_client()) if words else None
    results: dict[str, list[float]] = {}
    for start in range(0, len(words), MAX_BATCH_SIZE):
        batch = words[start : start + MAX_BATCH_SIZE]
        vectors = embed_texts(batch, client=sdk)
        results.update(zip(batch, vectors))
    atomic_write_pickle(output_path, results)
    atomic_write_json(metadata_path(output_path), vector_metadata(output_path, words, DIMENSIONS))
    return len(results)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        required=True,
        help="Ranked TRF JSON path",
    )
    parser.add_argument("--output", help="Output PKL path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_path = resolve_project_path(PROJECT_ROOT, args.input).resolve()
    output_path = (
        resolve_project_path(PROJECT_ROOT, args.output).resolve()
        if args.output
        else PROJECT_ROOT / "output" / "context_embeddings" / f"{input_path.parent.name}_trf.pkl"
    )
    try:
        count = run(input_path, output_path)
    except Exception as error:
        print(f"TRF embedding failed: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {count} TRF embeddings to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
