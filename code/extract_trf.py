"""Extract skill-related trigger words from final self-annotation decisions."""

from __future__ import annotations

import argparse
import math
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from common.run_contract import RUN_SCHEMA
from self_annotator.records import annotation_source
from common.io_utils import (
    atomic_write_json,
    load_json,
    resolve_project_path,
    sha256_file,
    validate_run_id,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STATUSES = {"accepted", "negative", "unsolved", "abstained"}


def normalize_token(token: str) -> str:
    """Case-fold and remove Unicode punctuation at a token's edges."""

    token = token.casefold()
    while token and unicodedata.category(token[0]).startswith("P"):
        token = token[1:]
    while token and unicodedata.category(token[-1]).startswith("P"):
        token = token[:-1]
    return token


def space_tokens(sentence: str) -> list[tuple[str, int, int]]:
    """Split on literal spaces while retaining character offsets."""

    result: list[tuple[str, int, int]] = []
    start = 0
    for raw in sentence.split(" "):
        end = start + len(raw)
        if raw:
            result.append((raw, start, end))
        start = end + 1
    return result


def validate_sources(value: Any) -> dict[int, str]:
    if not isinstance(value, list):
        raise TypeError("Sentence input must be a JSON array")
    sentences: dict[int, str] = {}
    for position, item in enumerate(value):
        if not isinstance(item, dict):
            raise TypeError(f"Input record {position} must be an object")
        idx, sentence = item.get("idx"), item.get("sentence")
        if type(idx) is not int or not isinstance(sentence, str) or not sentence.strip():
            raise ValueError(f"Input record {position} needs an integer idx and non-empty sentence")
        if idx in sentences:
            raise ValueError(f"Duplicate input idx: {idx}")
        sentences[idx] = sentence
    return sentences


def validate_decisions(
    value: Any, sentences: dict[int, str], source_sha256: str
) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise TypeError("Decisions input must be a JSONL sequence")
    seen: set[int] = set()
    decisions: list[dict[str, Any]] = []
    for position, item in enumerate(value):
        if not isinstance(item, dict):
            raise TypeError(f"Decision {position} must be an object")
        idx = item.get("idx")
        if type(idx) is not int or idx not in sentences or idx in seen:
            raise ValueError(f"Decision {position} has a missing, unknown, or duplicate idx: {idx!r}")
        sentence = sentences[idx]
        if item.get("sentence") != sentence:
            raise ValueError(f"Decision sentence differs from source for idx={idx}")
        if item.get("source_sha256") != source_sha256:
            raise ValueError(f"Decision source hash differs from input for idx={idx}")
        status = item.get("status")
        if status not in STATUSES:
            raise ValueError(f"Unknown decision status for idx={idx}: {status!r}")
        expected_label = 1 if status == "accepted" else (0 if status == "negative" else None)
        if item.get("has_skill") != expected_label:
            raise ValueError(f"Decision label disagrees with status for idx={idx}")
        details = item.get("accepted_span_details")
        if not isinstance(details, list) or (status == "accepted" and not details):
            raise ValueError(f"Decision spans are invalid for idx={idx}")
        if status != "accepted" and details:
            raise ValueError(f"Non-positive decision has accepted spans for idx={idx}")
        ranges: list[tuple[int, int]] = []
        for span in details:
            if not isinstance(span, dict):
                raise TypeError(f"Accepted span must be an object for idx={idx}")
            start, end, text = span.get("start"), span.get("end"), span.get("text")
            if (
                type(start) is not int
                or type(end) is not int
                or not isinstance(text, str)
                or not 0 <= start < end <= len(sentence)
                or sentence[start:end] != text
            ):
                raise ValueError(f"Accepted span does not match the sentence for idx={idx}")
            ranges.append((start, end))
        ranges.sort()
        if any(previous[1] > current[0] for previous, current in zip(ranges, ranges[1:])):
            raise ValueError(f"Accepted spans overlap for idx={idx}")
        seen.add(idx)
        decisions.append({"idx": idx, "status": status, "spans": ranges})
    if seen != sentences.keys():
        raise ValueError("Decisions do not cover every input idx")
    return sorted(decisions, key=lambda item: item["idx"])


def binary_mutual_information(
    positive_documents_with_word: int,
    all_documents_with_word: int,
    positive_documents: int,
    total_documents: int,
) -> float:
    """Compute I(word-present; positive-label) in nats from a 2x2 table."""

    if total_documents == 0:
        return 0.0
    n11 = positive_documents_with_word
    n10 = all_documents_with_word - n11
    n01 = positive_documents - n11
    n00 = total_documents - positive_documents - n10
    cells = (
        (n11, all_documents_with_word, positive_documents),
        (n10, all_documents_with_word, total_documents - positive_documents),
        (n01, total_documents - all_documents_with_word, positive_documents),
        (n00, total_documents - all_documents_with_word, total_documents - positive_documents),
    )
    return sum(
        count / total_documents * math.log(count * total_documents / (row_total * column_total))
        for count, row_total, column_total in cells
        if count
    )


def extract_trfs(
    sentences: dict[int, str],
    decisions: list[dict[str, Any]],
    *,
    rho: float = 3.0,
    num_per_domain: int = 40,
    min_positive_documents: int = 2,
) -> dict[str, Any]:
    """Rank positively associated skill vocabulary by binary MI."""

    if not math.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be a positive finite number")
    if type(num_per_domain) is not int or num_per_domain < 1:
        raise ValueError("num_per_domain must be a positive integer")
    if type(min_positive_documents) is not int or min_positive_documents < 1:
        raise ValueError("min_positive_documents must be a positive integer")

    skill_vocabulary: set[str] = set()
    all_tokens: Counter[str] = Counter()
    positive_tokens: Counter[str] = Counter()
    all_documents: Counter[str] = Counter()
    positive_documents: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()

    for decision in decisions:
        status = decision["status"]
        status_counts[status] += 1
        if status not in {"accepted", "negative"}:
            continue
        positive = status == "accepted"
        spans = decision["spans"]
        tokens: list[str] = []
        for raw, start, end in space_tokens(sentences[decision["idx"]]):
            word = normalize_token(raw)
            if not word:
                continue
            tokens.append(word)
            if positive and any(start < right and left < end for left, right in spans):
                skill_vocabulary.add(word)
        all_tokens.update(tokens)
        all_documents.update(set(tokens))
        if positive:
            positive_tokens.update(tokens)
            positive_documents.update(set(tokens))

    labeled_count = status_counts["accepted"] + status_counts["negative"]
    candidates: list[dict[str, Any]] = []
    for word in skill_vocabulary:
        count_positive = positive_tokens[word]
        positive_document_count = positive_documents[word]
        if count_positive == 0 or positive_document_count < min_positive_documents:
            continue
        ratio = all_tokens[word] / count_positive
        if ratio >= rho:
            continue
        lift = (positive_document_count / all_documents[word]) / (
            status_counts["accepted"] / labeled_count
        )
        if lift <= 1.0:
            continue
        candidates.append(
            {
                "word": word,
                "mutual_information": binary_mutual_information(
                    positive_documents[word],
                    all_documents[word],
                    status_counts["accepted"],
                    labeled_count,
                ),
                "token_count_skill_group": count_positive,
                "token_count_all_groups": all_tokens[word],
                "frequency_ratio": ratio,
                "lift": lift,
                "document_count_skill_group": positive_documents[word],
                "document_count_all_groups": all_documents[word],
            }
        )
    candidates.sort(key=lambda item: (-item["mutual_information"], item["word"]))
    selected = [{"rank": rank, **item} for rank, item in enumerate(candidates[:num_per_domain], 1)]
    return {
        "schema_version": RUN_SCHEMA, "mode": "trf",
        "parameters": {
            "rho": rho,
            "num_per_domain": num_per_domain,
            "min_positive_documents": min_positive_documents,
            "lift_threshold": 1.0,
            "tokenization": "literal_space",
            "normalization": "unicode_casefold_and_edge_punctuation_strip",
            "mutual_information_log": "natural",
        },
        "corpus": {
            "total_sentences": len(sentences),
            "positive_sentences": status_counts["accepted"],
            "negative_sentences": status_counts["negative"],
            "excluded_sentences": status_counts["unsolved"] + status_counts["abstained"],
            "skill_vocabulary_size": len(skill_vocabulary),
            "eligible_candidates": len(candidates),
        },
        "trfs": selected,
    }


def run(
    input_path: Path,
    decisions_path: Path,
    output_path: Path,
    *,
    rho: float = 3.0,
    num_per_domain: int = 40,
    min_positive_documents: int = 2,
) -> dict[str, Any]:
    if output_path.resolve() in {input_path.resolve(), decisions_path.resolve()}:
        raise ValueError("Output path must differ from input paths")
    source_hash = sha256_file(input_path)
    manifest, rows = annotation_source(decisions_path)
    decisions_hash = manifest["decisions_sha256"]
    sentences = validate_sources(load_json(input_path))
    decisions = validate_decisions(rows, sentences, source_hash)
    result = extract_trfs(
        sentences,
        decisions,
        rho=rho,
        num_per_domain=num_per_domain,
        min_positive_documents=min_positive_documents,
    )
    result["inputs"] = {
        "sentences": str(input_path.resolve()),
        "sentences_sha256": source_hash,
        "decisions": str(decisions_path.resolve()),
        "decisions_sha256": decisions_hash,
    }
    if output_path.exists():
        raise FileExistsError(f"TRF output already exists: {output_path}")
    atomic_write_json(output_path, result)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--input", default="data/raw/skill_sentences.json")
    parser.add_argument("--rho", type=float, default=3.0)
    parser.add_argument("--num-per-domain", type=int, default=40)
    parser.add_argument("--min-positive-documents", type=int, default=2)
    parser.add_argument("--output")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_id = validate_run_id(args.run_id)
        input_path = resolve_project_path(PROJECT_ROOT, args.input)
        decisions_path = PROJECT_ROOT / "output" / "self_annotator" / run_id / "selected" / "decisions.jsonl"
        output_path = (
            resolve_project_path(PROJECT_ROOT, args.output)
            if args.output
            else PROJECT_ROOT / "output" / "TRF" / run_id / "trf.json"
        )
        result = run(
            input_path,
            decisions_path,
            output_path,
            rho=args.rho,
            num_per_domain=args.num_per_domain,
            min_positive_documents=args.min_positive_documents,
        )
    except Exception as error:
        print(f"TRF extraction failed: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {len(result['trfs'])} TRFs to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
