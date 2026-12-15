"""Build Helpfulness prompt records offline without calling Qwen."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.io_utils import atomic_write_json, validate_run_id  # noqa: E402
from demo_retrieval.runtime import resolve_retrieval  # noqa: E402
from helpfulness_inference.runner import _prompt_records, parse_args  # noqa: E402


def run(args):
    validate_run_id(args.run_id)
    if args.resume:
        raise ValueError("--resume is only for online inference")
    view = resolve_retrieval(PROJECT_ROOT, args)
    for field in ("neighbors", "examples", "ranking_rule"):
        setattr(args, field, view["parameters"][field])
    records = _prompt_records(view, args)
    root = PROJECT_ROOT / "output" / "helpfulness_inference" / ".previews" / args.run_id
    root.mkdir(parents=True, exist_ok=False)
    atomic_write_json(root / "prompts" / "records.json", records)
    return {"preview_root": str(root), "queries": len(records),
            "resolved_inputs": {key: str(path) for key, path in view["paths"].items()}}


def main(argv=None):
    try:
        print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
        return 0
    except Exception as error:
        print(f"Helpfulness preview failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
