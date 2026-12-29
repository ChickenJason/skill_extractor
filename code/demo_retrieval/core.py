"""Shared, model-independent inputs and deterministic Skill example retrieval."""

from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Any

from self_annotator.records import annotation_source, check_artifact
from self_annotator.consensus import annotation_sample
from common.consensus import aggregate_consensus, canonical_prediction
from common.consensus.config import consensus_scope
from common.io_utils import load_json, read_jsonl, require
from demo_retrieval.ranking import RANKING_RULES, load_span_scores, rank_examples, score_decision


Vector = tuple[float, ...]
OPEN_TAG = "<skill>"
CLOSE_TAG = "</skill>"


def load_sentences(path: Path) -> list[dict[str, Any]]:
    """Discard source fields other than idx and sentence, including gold labels."""
    value = load_json(path)
    if not isinstance(value, list):
        raise TypeError(f"Sentence dataset must be a JSON array: {path}")
    records: list[dict[str, Any]] = []
    seen: set[int] = set()
    for position, item in enumerate(value):
        if not isinstance(item, dict):
            raise TypeError(f"Sentence record {position} must be an object")
        idx, sentence = item.get("idx"), item.get("sentence")
        if type(idx) is not int or idx in seen:
            raise ValueError(f"Sentence record {position} has invalid or duplicate idx: {idx!r}")
        if not isinstance(sentence, str) or not sentence.strip():
            raise ValueError(f"Sentence record {position} needs non-empty sentence")
        seen.add(idx)
        records.append({"idx": idx, "sentence": sentence})
    return sorted(records, key=lambda item: item["idx"])


def normalize_vector(value: Any, *, name: str, dimension: int | None) -> Vector:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{name} must be a non-empty numeric vector")
    if dimension is not None and len(value) != dimension:
        raise ValueError(f"{name} has dimension {len(value)}, expected {dimension}")
    if any(type(number) not in (int, float) or not math.isfinite(number) for number in value):
        raise ValueError(f"{name} contains a non-finite or non-numeric value")
    numbers = tuple(float(number) for number in value)
    norm = math.sqrt(sum(number * number for number in numbers))
    if not math.isfinite(norm) or norm == 0:
        raise ValueError(f"{name} has zero or non-finite norm")
    return tuple(number / norm for number in numbers)


def load_embeddings(
    path: Path, expected_keys: set[int] | set[str], *, name: str, dimension: int | None = None
) -> tuple[dict[Any, Vector], int]:
    """Load locally supplied pickle vectors with exact key and dimension coverage."""
    with path.open("rb") as handle:
        value = pickle.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"{name} embeddings must be a dict")
    key_type = int if all(type(key) is int for key in expected_keys) else str
    if any(type(key) is not key_type for key in value):
        raise ValueError(f"{name} embedding keys have the wrong type")
    if set(value) != expected_keys or len(value) != len(expected_keys):
        missing = sorted(expected_keys - set(value))
        extra = sorted(set(value) - expected_keys, key=str)
        raise ValueError(
            f"{name} embedding keys do not align (missing={missing[:5]}, extra={extra[:5]})"
        )
    normalized: dict[Any, Vector] = {}
    actual_dimension = dimension
    for key in sorted(expected_keys):
        vector = normalize_vector(value[key], name=f"{name}[{key!r}]", dimension=actual_dimension)
        if actual_dimension is None:
            actual_dimension = len(vector)
        normalized[key] = vector
    if actual_dimension is None:
        raise ValueError(f"{name} embeddings cannot be empty")
    return normalized, actual_dimension


def validate_pseudo_annotation(
    sentence: str, status: str, details: Any, *, idx: int
) -> dict[str, Any]:
    """Use accepted decision offsets, never substring replacement or inferred labels."""
    if status not in {"accepted", "negative"}:
        raise ValueError(f"Decision idx={idx} has invalid example status")
    expected = status == "accepted"
    if not isinstance(details, list) or (expected and not details) or (not expected and details):
        raise ValueError(f"Decision idx={idx} has inconsistent accepted_span_details")
    spans: list[dict[str, Any]] = []
    for detail in details:
        if not isinstance(detail, dict):
            raise ValueError(f"Decision idx={idx} has invalid accepted span")
        start, end, text = detail.get("start"), detail.get("end"), detail.get("text")
        if (type(start) is not int or type(end) is not int or not isinstance(text, str)
                or start < 0 or end <= start or end > len(sentence)
                or not text.strip() or sentence[start:end] != text):
            raise ValueError(f"Decision idx={idx} accepted span does not match sentence")
        spans.append({"start": start, "end": end, "text": text})
    spans.sort(key=lambda item: (item["start"], item["end"]))
    if any(left["end"] > right["start"] for left, right in zip(spans, spans[1:])):
        raise ValueError(f"Decision idx={idx} accepted spans overlap")
    if OPEN_TAG in sentence or CLOSE_TAG in sentence:
        raise ValueError(f"Decision idx={idx} contains a reserved Skill tag")
    return {"has_skill": expected, "spans": spans}


def validate_query_decision(query, decision):
    """A target's own decision is independent of the ranked example pool."""
    idx = query["idx"]
    if not isinstance(decision, dict) or not {"status", "spans"} <= decision.keys():
        raise ValueError(f"Missing or invalid query decision idx={idx}. Supply --query-decisions.")
    status, spans = decision["status"], decision["spans"]
    fields = {"status", "spans"}
    if status == "unsolved":
        fields.update(("samples", "existence_positive"))
        samples = decision.get("samples")
        require(isinstance(samples, list) and len(samples) == 5
                and sum(item is not None for item in samples) >= 3
                and type(decision.get("existence_positive")) is bool,
                f"Missing five sample results for idx={idx}. Rebuild the retrieval snapshot.")
        for item in samples:
            if item is not None:
                require(canonical_prediction(query["sentence"], item) == item,
                        f"Invalid sample evidence idx={idx}")
    require(set(decision) == fields, f"Invalid query decision fields idx={idx}")
    if status in ("unsolved", "abstained"):
        if spans != []:
            raise ValueError(f"Unresolved query decision idx={idx} cannot contain accepted spans")
    else:
        expected = validate_pseudo_annotation(query["sentence"], status, spans, idx=idx)
        if spans != expected["spans"]:
            raise ValueError(f"Invalid query decision span order or fields idx={idx}")
    return decision


def _verified_samples(path, manifest, targets):
    """Read only parsed, published annotations. Never put raw replies or failures in prompts."""
    parsed = path.parent.parent / "parsed/samples.jsonl"
    check_artifact(parsed, manifest["parsed_sha256"])
    grouped = {idx: {} for idx in targets}
    for row in read_jsonl(parsed):
        idx, pos = row.get("idx"), row.get("sample_index")
        if idx not in targets:
            continue
        require(type(idx) is int and type(pos) is int and 0 <= pos < 5 and pos not in grouped[idx]
                and row.get("sentence") == targets[idx]["sentence"],
                f"Invalid parsed sample identity idx={idx}")
        grouped[idx][pos] = annotation_sample(row, targets[idx]["sentence"])
    for idx, slots in grouped.items():
        require(len(slots) == 5, f"Expected five sample positions for idx={idx}")
    return {idx: [slots[i] for i in range(5)] for idx, slots in grouped.items()}


def query_decisions(queries, rows, path, manifest, *, require_five=False):
    """Bind unresolved targets to their evidence. A deferred target needs five valid answers."""
    by_idx = {row["idx"]: row for row in rows}
    matched = {q["idx"]: q for q in queries if q["idx"] in by_idx
               and by_idx[q["idx"]]["sentence"] == q["sentence"]}
    targets = {i: q for i, q in matched.items() if by_idx[i]["status"] == "unsolved"
               or (require_five and by_idx[i]["status"] != "abstained")}
    evidence = _verified_samples(path, manifest, targets) if targets else {}
    result = {}
    for query in queries:
        idx = query["idx"]
        row = by_idx.get(idx)
        if idx not in matched:
            if require_five and row is not None:
                raise ValueError(f"Updated annotation sentence differs idx={idx}")
            result[idx] = None
            continue
        status = row.get("status")
        spans = row.get("accepted_span_details", [])
        if status in ("accepted", "negative"):
            spans = validate_pseudo_annotation(query["sentence"], status, spans, idx=idx)["spans"]
        decision = {"status": status, "spans": spans}
        if idx in evidence:
            samples = evidence[idx]
            if require_five and any(s.error is not None for s in samples):
                result[idx] = None
                continue
            actual = aggregate_consensus(idx=idx, sentence=query["sentence"], samples=samples,
                                         total_samples=5, config=manifest["settings"]["aggregation"])
            require(actual.status == status, f"Decision differs from parsed samples idx={idx}")
            if status == "unsolved":
                decision.update(samples=[s.prediction for s in samples],
                                existence_positive=actual.existence_consensus["outcome"] == "positive")
            else:
                expected = validate_pseudo_annotation(query["sentence"], status,
                                                      actual.accepted_span_details, idx=idx)
                require(spans == expected["spans"], f"Decision spans differ from samples idx={idx}")
        result[idx] = validate_query_decision(query, decision)
    return result


def load_decisions(
    rows: list[dict[str, Any]], demos: list[dict[str, Any]], *, ranking_rule: str = "exact_votes",
) -> dict[int, dict[str, Any]]:
    sentences = {item["idx"]: item["sentence"] for item in demos}
    decisions: dict[int, dict[str, Any]] = {}
    for item in rows:
        idx = item.get("idx")
        if type(idx) is not int or idx not in sentences or idx in decisions:
            raise ValueError(f"Decision has unknown or duplicate idx: {idx!r}")
        if item.get("sentence") != sentences[idx]:
            raise ValueError(f"Decision idx={idx} does not match example sentence")
        status = item.get("status")
        if status not in {"accepted", "negative", "unsolved", "abstained"}:
            raise ValueError(f"Decision idx={idx} has unknown status {status!r}")
        if status in {"accepted", "negative"}:
            pseudo = validate_pseudo_annotation(
                sentences[idx], status, item.get("accepted_span_details"), idx=idx,
            )
            decisions[idx] = {"status": status, "pseudo_annotation": pseudo, "raw_decision": item}
            if ranking_rule == "exact_votes":
                decisions[idx]["score_source"] = score_decision(item)
        else:
            decisions[idx] = {"status": status, "raw_decision": item}
    if set(decisions) != set(sentences):
        raise ValueError("Decisions do not cover every example idx")
    return decisions


@consensus_scope()
def load_inputs(paths: dict[str, Path], *, ranking_rule: str = "exact_votes") -> dict[str, Any]:
    if ranking_rule not in RANKING_RULES:
        raise ValueError(f"Unknown ranking rule: {ranking_rule}")
    demos = load_sentences(paths["demo_input"])
    queries = load_sentences(paths["query_input"])
    if not demos or not queries:
        raise ValueError("Example and query datasets must be non-empty")
    for query in queries:
        if OPEN_TAG in query["sentence"] or CLOSE_TAG in query["sentence"]:
            raise ValueError(
                f"Query idx={query['idx']} contains a reserved Skill tag in its source sentence"
            )
    from common.provenance import annotation_origin, check_dataset
    manifest, rows = annotation_source(paths["decisions"])
    origin = annotation_origin(manifest)
    check_dataset(origin, paths["demo_input"], demos)
    decisions = load_decisions(rows, demos, ranking_rule=ranking_rule)
    if ranking_rule != "exact_votes":
        if "uncertainty_audit" not in paths:
            raise ValueError(f"Ranking rule {ranking_rule} requires an uncertainty audit")
        check_artifact(paths["uncertainty_audit"], origin["audit_sha256"])
        scores = load_span_scores(
            paths["uncertainty_audit"],
            {idx: item["raw_decision"] for idx, item in decisions.items()}, ranking_rule,
        )
        for idx, score in scores.items():
            decisions[idx]["score_source"] = score
    demo_vectors, dimension = load_embeddings(
        paths["demo_embeddings"], {item["idx"] for item in demos}, name="example"
    )
    query_vectors, _ = load_embeddings(
        paths["query_embeddings"], {item["idx"] for item in queries},
        name="query", dimension=dimension,
    )
    eligible = [
        {**item, "status": decisions[item["idx"]]["status"],
         "score_source": decisions[item["idx"]]["score_source"],
         "pseudo_annotation": decisions[item["idx"]]["pseudo_annotation"]}
        for item in demos if "score_source" in decisions[item["idx"]]
    ]
    return {
        "annotation": origin, "demos": eligible, "queries": queries, "demo_vectors": demo_vectors,
        "query_decisions": query_decisions(queries, rows, paths["decisions"], manifest),
        "query_vectors": query_vectors, "same_dataset": demos == queries,
        "dimension": dimension,
    }


def retrieve(
    query: dict[str, Any], inputs: dict[str, Any], *, neighbors: int = 50, examples: int = 16
) -> dict[str, Any]:
    if type(neighbors) is not int or neighbors < 1 or type(examples) is not int or examples < 1:
        raise ValueError("neighbors and examples must be positive integers")
    nearest, selected = rank_examples(query, inputs, neighbors=neighbors, examples=examples)
    annotations = {demo["idx"]: demo.get("pseudo_annotation") for demo in inputs["demos"]}
    def enrich(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{**row, "pseudo_annotation": annotations[row["idx"]]} for row in rows]
    return {"idx": query["idx"], "sentence": query["sentence"],
            "nearest": enrich(nearest), "demonstrations": enrich(selected)}
