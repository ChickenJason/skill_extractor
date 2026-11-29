"""Portable, validated retrieval snapshots shared by inference branches."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from common.io_utils import atomic_write_json, load_json, utc_now
from demo_retrieval.core import (
    CLOSE_TAG, OPEN_TAG, load_sentences, retrieve, validate_pseudo_annotation,
)
from demo_retrieval.ranking import RANKING_RULES, RANKING_VERSION


SCHEMA_VERSION = 1
TIE_BREAK = "score_desc, similarity_desc, idx_asc"
FILES = ("manifest.json", "records.json", "selected_vectors.json")


def effective_parameters(
    *, neighbors: int | None, examples: int | None, ranking_rule: str | None,
    saved: dict[str, Any] | None = None,
) -> dict[str, Any]:
    defaults = {"neighbors": 50, "examples": 16, "ranking_rule": "exact_votes"}
    requested = {"neighbors": neighbors, "examples": examples, "ranking_rule": ranking_rule}
    result = {}
    for key, value in requested.items():
        if saved is not None:
            if value is not None and value != saved.get(key):
                raise ValueError(f"Retrieval parameter {key} conflicts with snapshot")
            result[key] = saved.get(key)
        else:
            result[key] = defaults[key] if value is None else value
    if (type(result["neighbors"]) is not int or result["neighbors"] < 1
            or type(result["examples"]) is not int or result["examples"] < 1
            or result["ranking_rule"] not in RANKING_RULES):
        raise ValueError("Retrieval parameters must have positive counts and a known ranking rule")
    return result


def save_snapshot(
    root: Path, inputs: dict[str, Any], *, parameters: dict[str, Any],
    sources: dict[str, Path],
) -> dict[str, Any]:
    params = effective_parameters(**parameters)
    records = [retrieve(query, inputs, neighbors=params["neighbors"],
                        examples=params["examples"]) for query in inputs["queries"]]
    selected_ids = {item["idx"] for record in records for item in record["demonstrations"]}
    vectors = {str(idx): list(inputs["demo_vectors"][idx]) for idx in sorted(selected_ids)}
    stable_manifest = {
        "schema_version": SCHEMA_VERSION,
        "ranking_version": RANKING_VERSION,
        "parameters": {**params, "tie_break": TIE_BREAK},
        "sources": {key: str(path.resolve()) for key, path in sorted(sources.items())},
        "query_count": len(inputs["queries"]),
        "eligible_examples": len(inputs["demos"]),
        "vector_dimension": inputs["dimension"],
        "same_dataset": inputs["same_dataset"],
    }
    existing = [root / name for name in FILES]
    if any(path.exists() for path in existing):
        if not all(path.is_file() for path in existing):
            raise FileExistsError(f"Incomplete retrieval snapshot already exists: {root}")
        old_manifest = load_json(existing[0])
        old_stable = {key: value for key, value in old_manifest.items() if key != "created_at"}
        if (old_stable != stable_manifest or load_json(existing[1]) != records
                or load_json(existing[2]) != vectors):
            raise FileExistsError(f"Retrieval snapshot ID already contains different data: {root}")
        return old_manifest
    root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(root / "records.json", records)
    atomic_write_json(root / "selected_vectors.json", vectors)
    manifest = {**stable_manifest, "created_at": utc_now()}
    atomic_write_json(root / "manifest.json", manifest)
    return manifest


def _validate_example(item: Any, *, rule: str, query: dict[str, Any], same: bool) -> None:
    if not isinstance(item, dict):
        raise ValueError("Snapshot example must be an object")
    idx, sentence, status = item.get("idx"), item.get("sentence"), item.get("decision_status")
    if type(idx) is not int or not isinstance(sentence, str) or not sentence.strip():
        raise ValueError("Snapshot example has invalid idx or sentence")
    if idx == query["idx"] and (same or sentence == query["sentence"]):
        raise ValueError(f"Snapshot query idx={query['idx']} includes its own example")
    similarity = item.get("similarity")
    consistency = item.get("consistency")
    if (type(similarity) not in (int, float) or not math.isfinite(similarity)
            or not -1.00000001 <= similarity <= 1.00000001
            or not isinstance(consistency, dict)
            or consistency.get("ranking_rule") != rule
            or type(consistency.get("score")) not in (int, float)
            or not math.isfinite(consistency["score"])):
        raise ValueError(f"Snapshot example idx={idx} has invalid similarity or consistency")
    pseudo = item.get("pseudo_annotation")
    if not isinstance(pseudo, dict) or type(pseudo.get("has_skill")) is not bool:
        raise ValueError(f"Snapshot example idx={idx} has invalid pseudo annotation")
    expected = validate_pseudo_annotation(
        sentence, status, pseudo.get("spans"), idx=idx
    )
    if pseudo != expected:
        raise ValueError(f"Snapshot example idx={idx} has inconsistent pseudo annotation")


def load_snapshot(
    root: Path, test_set: Path, *, neighbors: int | None = None,
    examples: int | None = None, ranking_rule: str | None = None,
) -> dict[str, Any]:
    """Validate a snapshot against the actual query records without rerunning retrieval."""
    if not all((root / name).is_file() for name in FILES):
        raise FileNotFoundError(f"Retrieval snapshot is missing required files: {root}")
    manifest = load_json(root / "manifest.json")
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION
            or manifest.get("ranking_version") != RANKING_VERSION):
        raise ValueError("Unsupported retrieval snapshot structure or ranking version")
    if (not isinstance(manifest.get("sources"), dict)
            or any(not isinstance(key, str) or not isinstance(value, str)
                   for key, value in manifest["sources"].items())
            or type(manifest.get("eligible_examples")) is not int
            or manifest["eligible_examples"] < 0):
        raise ValueError("Retrieval snapshot has invalid input sources or example count")
    saved = manifest.get("parameters")
    if not isinstance(saved, dict) or saved.get("tie_break") != TIE_BREAK:
        raise ValueError("Retrieval snapshot has invalid ranking parameters")
    params = effective_parameters(neighbors=neighbors, examples=examples,
                                  ranking_rule=ranking_rule, saved=saved)
    queries = load_sentences(test_set)
    for query in queries:
        if OPEN_TAG in query["sentence"] or CLOSE_TAG in query["sentence"]:
            raise ValueError(
                f"Query idx={query['idx']} contains a reserved Skill tag in its source sentence"
            )
    records = load_json(root / "records.json")
    if (not isinstance(records, list) or not queries or len(records) != len(queries)
            or manifest.get("query_count") != len(queries)):
        raise ValueError("Retrieval snapshot query count differs from test set")
    same = manifest.get("same_dataset")
    if type(same) is not bool:
        raise ValueError("Retrieval snapshot has invalid dataset relationship")
    selected_ids: set[int] = set()
    for query, record in zip(queries, records):
        if not isinstance(record, dict) or (record.get("idx"), record.get("sentence")) != (
            query["idx"], query["sentence"]
        ):
            raise ValueError(f"Retrieval snapshot query idx/sentence differs at idx={query['idx']}")
        nearest, selected = record.get("nearest"), record.get("demonstrations")
        if (not isinstance(nearest, list) or not isinstance(selected, list)
                or len(nearest) > params["neighbors"] or len(selected) > params["examples"]):
            raise ValueError(f"Retrieval snapshot has invalid candidate count at idx={query['idx']}")
        for item in nearest:
            _validate_example(item, rule=params["ranking_rule"], query=query, same=same)
        ids = [item["idx"] for item in nearest]
        if len(ids) != len(set(ids)) or nearest != sorted(
            nearest, key=lambda item: (-item["similarity"], item["idx"])
        ):
            raise ValueError(f"Retrieval snapshot nearest order differs at idx={query['idx']}")
        expected = sorted(nearest, key=lambda item: (
            -item["consistency"]["score"], -item["similarity"], item["idx"]
        ))[:params["examples"]]
        if selected != expected:
            raise ValueError(f"Retrieval snapshot selected order differs at idx={query['idx']}")
        selected_ids.update(item["idx"] for item in selected)
    dimension = manifest.get("vector_dimension")
    if type(dimension) is not int or dimension < 1:
        raise ValueError("Retrieval snapshot has invalid vector dimension")
    raw_vectors = load_json(root / "selected_vectors.json")
    if not isinstance(raw_vectors, dict) or set(raw_vectors) != {str(idx) for idx in selected_ids}:
        raise ValueError("Retrieval snapshot selected vectors do not align")
    vectors = {}
    for idx in sorted(selected_ids):
        value = raw_vectors[str(idx)]
        if (not isinstance(value, list) or len(value) != dimension
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)):
            raise ValueError(f"Retrieval snapshot vector idx={idx} is invalid")
        norm = math.sqrt(sum(float(v) ** 2 for v in value))
        if not math.isfinite(norm) or not math.isclose(norm, 1.0, abs_tol=1e-8):
            raise ValueError(f"Retrieval snapshot vector idx={idx} is not normalized")
        vectors[idx] = tuple(float(v) for v in value)
    return {"manifest": manifest, "parameters": params, "queries": queries,
            "records": records, "by_idx": {r["idx"]: r for r in records},
            "demo_vectors": vectors, "dimension": dimension}
