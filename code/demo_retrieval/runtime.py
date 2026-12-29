"""Resolve direct retrieval or a fixed snapshot into one branch-neutral view."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from common.io_utils import resolve_project_path
from demo_retrieval.cli import raw_paths, reject_raw_only
from demo_retrieval.core import load_inputs, query_decisions, retrieve
from demo_retrieval.ranking import ranking_metadata
from demo_retrieval.snapshot import effective_parameters, load_snapshot


def resolve_retrieval(project_root: Path, args: Any) -> dict[str, Any]:
    view = _retrieve(project_root, args)
    origin = view["upstream"]["annotation"]
    if getattr(args, "query_decisions", None):
        from common.provenance import annotation_origin
        from self_annotator.records import annotation_source
        path = resolve_project_path(project_root, args.query_decisions).resolve()
        manifest, rows = annotation_source(path)
        origin = annotation_origin(manifest)
        view["query_decisions"] = query_decisions(view["queries"], rows, path, manifest)
        view["paths"]["query_decisions"] = path
    view["upstream"]["query_annotation"] = origin
    return view


def _retrieve(project_root: Path, args: Any) -> dict[str, Any]:
    if args.retrieval_input:
        reject_raw_only(args)
        test_set = resolve_project_path(project_root, args.query_input).resolve()
        root = resolve_project_path(project_root, args.retrieval_input).resolve()
        snapshot = load_snapshot(
            root, test_set, neighbors=args.neighbors, examples=args.examples,
            ranking_rule=args.ranking_rule,
        )
        manifest = snapshot["manifest"]
        return {
            "upstream": {"annotation": manifest["annotation"], "snapshot": manifest["identity"]},
            "query_decisions": snapshot["query_decisions"],
            "queries": snapshot["queries"], "by_idx": snapshot["by_idx"],
            "demo_vectors": snapshot["demo_vectors"], "dimension": snapshot["dimension"],
            "parameters": snapshot["parameters"],
            "ranking_metadata": {"ranking_version": manifest.get("ranking_version"),
                                 "tie_break": manifest["parameters"].get("tie_break")},
            "paths": {"query_input": test_set, "retrieval_input": root,
                      "snapshot_decisions": Path(manifest["sources"]["decisions"])},
            "source": {"mode": "snapshot", "path": str(root)},
            "eligible_examples": manifest.get("eligible_examples"),
        }
    params = effective_parameters(
        neighbors=args.neighbors, examples=args.examples, ranking_rule=args.ranking_rule
    )
    paths = raw_paths(project_root, args, ranking_rule=params["ranking_rule"])
    inputs = load_inputs(paths, ranking_rule=params["ranking_rule"])
    limited = inputs["queries"][:args.limit] if getattr(args, "limit", None) is not None else inputs["queries"]
    by_idx = {
        query["idx"]: retrieve(query, inputs, neighbors=params["neighbors"],
                               examples=params["examples"])
        for query in limited
    }
    return {
        "upstream": {"annotation": inputs["annotation"]},
        "query_decisions": inputs["query_decisions"],
        "queries": inputs["queries"], "by_idx": by_idx,
        "demo_vectors": inputs["demo_vectors"], "dimension": inputs["dimension"],
        "parameters": params, "paths": paths,
        "ranking_metadata": ranking_metadata(params["ranking_rule"]),
        "source": {"mode": "direct", "path": None},
        "eligible_examples": len(inputs["demos"]),
    }
