"""Build a reusable offline 50-to-16 Skill example retrieval snapshot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.consensus.config import consensus_scope  # noqa: E402
from common.io_utils import validate_run_id  # noqa: E402
from demo_retrieval.cli import raw_paths  # noqa: E402
from demo_retrieval.core import load_inputs  # noqa: E402
from demo_retrieval.ranking import RANKING_RULES  # noqa: E402
from demo_retrieval.snapshot import effective_parameters, save_snapshot  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-id", required=True)
    parser.add_argument("--example-set", dest="demo_input", required=True)
    parser.add_argument("--test-set", dest="query_input", required=True)
    parser.add_argument(
        "--decisions", required=True, help="Path to the selected self-annotation decisions JSONL"
    )
    parser.add_argument("--demo-embeddings")
    parser.add_argument("--query-embeddings")
    parser.add_argument("--neighbors", type=int, default=50)
    parser.add_argument("--examples", type=int, default=16)
    parser.add_argument("--ranking-rule", choices=RANKING_RULES, default="exact_votes")
    parser.add_argument("--uncertainty-audit")
    return parser.parse_args(argv)


@consensus_scope()
def run(args: argparse.Namespace) -> dict[str, object]:
    validate_run_id(args.retrieval_id)
    params = effective_parameters(neighbors=args.neighbors, examples=args.examples,
                                  ranking_rule=args.ranking_rule)
    paths = raw_paths(PROJECT_ROOT, args, ranking_rule=params["ranking_rule"])
    inputs = load_inputs(paths, ranking_rule=params["ranking_rule"])
    root = PROJECT_ROOT / "output" / "demo_retrieval" / args.retrieval_id
    manifest = save_snapshot(root, inputs, parameters=params, sources=paths)
    return {"retrieval_root": str(root), "queries": manifest["query_count"],
            "eligible_examples": manifest["eligible_examples"],
            "parameters": params,
            "resolved_inputs": {key: str(path) for key, path in paths.items()}}


def main(argv: list[str] | None = None) -> int:
    try:
        print(json.dumps(run(parse_args(argv)), ensure_ascii=False, indent=2))
        return 0
    except Exception as error:
        print(f"Demo retrieval failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
