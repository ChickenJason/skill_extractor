"""Path resolution shared by standalone retrieval and both inference branches."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from common.io_utils import resolve_project_path


RAW_ONLY_FIELDS = (
    "demo_input", "decisions", "demo_embeddings", "query_embeddings", "uncertainty_audit"
)


def auto_embedding_path(project_root: Path, input_path: Path, *, kind: str,
                        override_flag: str) -> Path:
    path = (project_root / "output" / "context_embeddings" / f"{input_path.stem}.pkl").resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"No matching {kind} embedding for {input_path.name}: {path}. "
            f"Generate it or pass {override_flag}."
        )
    return path


def raw_paths(project_root: Path, args: Any, *, ranking_rule: str) -> dict[str, Path]:
    if not args.decisions or not str(args.decisions).strip():
        raise ValueError("Direct retrieval requires --decisions")
    if args.uncertainty_audit and ranking_rule == "exact_votes":
        raise ValueError("--uncertainty-audit requires --ranking-rule span_f1 or span_jaccard")
    demo_input = resolve_project_path(project_root, args.demo_input).resolve()
    query_input = resolve_project_path(project_root, args.query_input).resolve()
    for kind, path in (("example set", demo_input), ("test set", query_input)):
        if not path.is_file():
            raise FileNotFoundError(f"{kind} file does not exist: {path}")
    demo_embeddings = (
        resolve_project_path(project_root, args.demo_embeddings).resolve()
        if args.demo_embeddings else auto_embedding_path(
            project_root, demo_input, kind="example", override_flag="--demo-embeddings"
        )
    )
    query_embeddings = (
        resolve_project_path(project_root, args.query_embeddings).resolve()
        if args.query_embeddings else auto_embedding_path(
            project_root, query_input, kind="test", override_flag="--query-embeddings"
        )
    )
    decisions = resolve_project_path(project_root, args.decisions).resolve()
    paths = {
        "demo_input": demo_input, "query_input": query_input,
        "demo_embeddings": demo_embeddings, "query_embeddings": query_embeddings,
        "decisions": decisions,
    }
    if ranking_rule in {"span_f1", "span_jaccard"}:
        audit = (
            resolve_project_path(project_root, args.uncertainty_audit).resolve()
            if args.uncertainty_audit else decisions.parent.parent / "aggregated" /
            "uncertainty_audit.jsonl"
        )
        if not audit.is_file():
            raise FileNotFoundError(
                f"Ranking rule {ranking_rule} requires uncertainty audit: {audit}. "
                "Pass --uncertainty-audit to override."
            )
        paths["uncertainty_audit"] = audit
    return paths


def check_inputs(parser, args, *, trf_required=False):
    if getattr(args, "resume", False):
        if getattr(args, "retrieval_input", None):
            try:
                reject_raw_only(args)
            except ValueError as error:
                parser.error(str(error))
        return
    required = {"--test-set": args.query_input}
    if not args.retrieval_input:
        required["--example-set"] = args.demo_input
        required["--decisions"] = args.decisions
    if trf_required:
        required["--trf-input"] = getattr(args, "trf_input", None)
        required["--trf-embeddings"] = getattr(args, "trf_embeddings", None)
    missing = [flag for flag, value in required.items() if not value]
    if missing:
        parser.error(f"required input arguments are missing: {', '.join(missing)}")


def reject_raw_only(args: Any) -> None:
    present = ["--example-set" if name == "demo_input" else f"--{name.replace('_', '-')}" for name in RAW_ONLY_FIELDS
               if getattr(args, name, None) is not None]
    if present:
        raise ValueError(f"Raw retrieval inputs cannot accompany --retrieval-input: {present}")
