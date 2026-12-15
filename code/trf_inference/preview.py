"""Build TRF prompt records offline without calling Qwen or touching online runs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.io_utils import atomic_write_json, resolve_project_path, validate_run_id  # noqa: E402
from demo_retrieval.runtime import resolve_retrieval  # noqa: E402
from trf_inference.core import load_trf_inputs  # noqa: E402
from trf_inference.runner import _prompt_records, parse_args  # noqa: E402


def run(args):
    validate_run_id(args.run_id)
    if args.resume:
        raise ValueError("--resume is only for online inference")
    view = resolve_retrieval(PROJECT_ROOT, args)
    for field in ("neighbors", "examples", "ranking_rule"):
        setattr(args, field, view["parameters"][field])
    paths = {
        "trf_input": resolve_project_path(PROJECT_ROOT, args.trf_input).resolve(),
        "trf_embeddings": resolve_project_path(PROJECT_ROOT, args.trf_embeddings).resolve(),
    }
    inputs = {**view, **load_trf_inputs(paths, view["dimension"])}
    records = _prompt_records(inputs, args)
    root = PROJECT_ROOT / "output" / "trf_inference" / ".previews" / args.run_id
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "prompts" / "records.json", records)
    return {"preview_root": str(root), "queries": len(records)}


def main(argv=None):
    try:
        print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
        return 0
    except Exception as error:
        print(f"TRF preview failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
