"""Portable, validated retrieval snapshots shared by inference branches."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from common.provenance import check_origin
from common.io_utils import sha256_file, sha256_json, require
from common.io_utils import atomic_write_json, load_json, utc_now
from demo_retrieval.core import (
    CLOSE_TAG, OPEN_TAG, load_sentences, retrieve, validate_pseudo_annotation, validate_query_decision,
)
from demo_retrieval.ranking import RANKING_RULES, ranking_metadata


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
    metadata = ranking_metadata(params["ranking_rule"])
    records = [retrieve(query, inputs, neighbors=params["neighbors"],
                        examples=params["examples"]) for query in inputs["queries"]]
    for record in records:
        record["query_decision"] = inputs["query_decisions"][record["idx"]]
    selected_ids = {item["idx"] for record in records for item in record["demonstrations"]}
    vectors = {str(idx): list(inputs["demo_vectors"][idx]) for idx in sorted(selected_ids)}
    check_origin(inputs["annotation"])
    stable_manifest = {
        "annotation": inputs["annotation"], "queries_sha256": sha256_json(inputs["queries"]),

        "mode": "retrieval",
        "parameters": {**params, "tie_break": metadata["tie_break"]},
        "sources": {key: str(path.resolve()) for key, path in sorted(sources.items())},
        "query_count": len(inputs["queries"]),
        "eligible_examples": len(inputs["demos"]),
        "vector_dimension": inputs["dimension"],
        "same_dataset": inputs["same_dataset"],
    }
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "records.json", records)
    atomic_write_json(root / "selected_vectors.json", vectors)
    stable_manifest["contents"] = {name: sha256_file(root / name) for name in FILES[1:]}
    manifest = {**stable_manifest, "created_at": utc_now(), "identity": sha256_json(stable_manifest)}
    atomic_write_json(root / "manifest.json", manifest)
    return manifest


def _validate_selected(item: Any, *, query: dict[str, Any], same: bool) -> None:
    if not isinstance(item, dict):
        raise ValueError("Snapshot example must be an object")
    idx, sentence, status = item.get("idx"), item.get("sentence"), item.get("decision_status")
    if type(idx) is not int or not isinstance(sentence, str) or not sentence.strip():
        raise ValueError("Snapshot example has invalid idx or sentence")
    if idx == query["idx"] and (same or sentence == query["sentence"]):
        raise ValueError(f"Snapshot query idx={query['idx']} includes its own example")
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
    """Trust the saved ranking and validate the queries, selected examples and vectors."""
    if not all((root / name).is_file() for name in FILES):
        raise FileNotFoundError(f"Retrieval snapshot is missing required files: {root}")
    manifest = load_json(root / "manifest.json")
    require(isinstance(manifest, dict) and manifest.get("mode") == "retrieval",
            "Unsupported retrieval snapshot mode")
    require(set(manifest) == {
        "mode", "annotation", "queries_sha256", "parameters", "sources",
        "query_count", "eligible_examples", "vector_dimension", "same_dataset",
        "contents", "created_at", "identity",
    }, "Invalid retrieval snapshot manifest fields")
    saved = manifest.get("parameters")
    if not isinstance(saved, dict) or set(saved) != {"neighbors", "examples", "ranking_rule", "tie_break"}:
        raise ValueError("Retrieval snapshot has invalid ranking parameters")
    params = effective_parameters(neighbors=neighbors, examples=examples,
                                  ranking_rule=ranking_rule, saved=saved)
    metadata = ranking_metadata(params["ranking_rule"])
    check_origin(manifest.get("annotation"))
    require(saved.get("tie_break") == metadata["tie_break"], "Invalid retrieval ranking order")
    require(manifest.get("contents") == {name: sha256_file(root / name) for name in FILES[1:]},
            "Retrieval snapshot contents differ")
    queries = load_sentences(test_set)
    require(manifest.get("queries_sha256") == sha256_json(queries), "Retrieval snapshot query differs")
    require(manifest.get("identity") == sha256_json({
        k: v for k, v in manifest.items() if k not in ("created_at", "identity")
    }), "Retrieval snapshot metadata differs")
    records = load_json(root / "records.json")
    if not isinstance(records, list) or not queries or len(records) != len(queries):
        raise ValueError("Retrieval snapshot query count differs from test set")
    same = manifest.get("same_dataset") is True
    selected_ids: set[int] = set()
    decisions = {}
    for query, record in zip(queries, records):
        if OPEN_TAG in query["sentence"] or CLOSE_TAG in query["sentence"]:
            raise ValueError(
                f"Query idx={query['idx']} contains a reserved Skill tag in its source sentence"
            )
        if (not isinstance(record, dict) or type(record.get("idx")) is not int
                or record["idx"] != query["idx"] or record.get("sentence") != query["sentence"]):
            raise ValueError(f"Retrieval snapshot query idx/sentence differs at idx={query['idx']}")
        require("query_decision" in record, "Missing query_decision. Rebuild the retrieval snapshot.")
        decision = record.pop("query_decision")
        if same or decision is not None:
            validate_query_decision(query, decision)
        decisions[query["idx"]] = decision
        selected = record.get("demonstrations")
        if not isinstance(record.get("nearest"), list) or not isinstance(selected, list):
            raise ValueError(f"Retrieval snapshot requires example lists at idx={query['idx']}")
        seen: set[int] = set()
        for item in selected:
            _validate_selected(item, query=query, same=same)
            if item["idx"] in seen:
                raise ValueError(f"Duplicate snapshot example idx={item['idx']} for query {query['idx']}")
            seen.add(item["idx"])
        selected_ids.update(seen)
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
            "query_decisions": decisions,
            "records": records, "by_idx": {r["idx"]: r for r in records},
            "demo_vectors": vectors, "dimension": dimension}
