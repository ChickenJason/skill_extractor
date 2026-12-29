"""Run independent Helpfulness sampling or multi-round self-reflection."""

import argparse
import json
import sys
from pathlib import Path

if str(CODE_ROOT := Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.io_utils import load_json, require, validate_run_id

from helpfulness_interaction import sampling_runner

PROJECT_ROOT = CODE_ROOT.parent


def mode_option_error(args, variant):
    if variant == "self_reflection" and any(
        getattr(args, key) is not None for key in ("samples", "temperature")
    ):
        return "--samples and --temperature require multi_sample"
    if variant == "multi_sample" and args.reflection_rounds is not None:
        return "--reflection-rounds requires --variant self_reflection"
    if variant != "self_reflection" and args.reflection_workspace is not None:
        return "--reflection-workspace requires --variant self_reflection"
    return None


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--helpfulness-run",
                        help="Source directory (new runs only)")
    # Preserve omitted values so resume can distinguish overrides from defaults.
    parser.add_argument("--variant", choices=("multi_sample", "self_reflection"), help="Default: multi_sample")
    parser.add_argument("--scope", choices=("all",), help="Default: all")
    parser.add_argument("--samples", type=int, help="Complete samples per query (default: 5)")
    parser.add_argument("--workers", type=int,
                        help="Maximum simultaneous sampling or reflection conversations (default: 1)")
    parser.add_argument("--reflection-rounds", type=int,
                        help="Additional Stage 2 and 3 rounds (default: 1; 0 keeps baseline)")
    parser.add_argument("--reflection-workspace", choices=("latest", "revision_focus"),
                        help="Reflection context (default: latest, resume: frozen strategy)")
    parser.add_argument("--temperature", type=float, help="Sampling temperature (default: 0.7)")
    parser.add_argument("--limit", type=int, help="First N queries in idx order")
    parser.add_argument("--model")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reaggregate-from", help="Offline re-vote a Helpfulness sampling run")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)
    for name in ("samples", "workers", "limit", "max_tokens"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.reflection_rounds is not None and args.reflection_rounds < 0:
        parser.error("--reflection-rounds must be nonnegative")
    if args.reaggregate_from:
        if args.resume or args.variant not in (None, "multi_sample") or any(getattr(args, key) is not None
                              for key in sampling_runner.REAGGREGATION_FORBIDDEN):
            parser.error("--reaggregate-from accepts only a new --run-id, optional "
                         "multi_sample variant and --no-progress")
    elif not args.resume and not args.helpfulness_run:
        parser.error("New runs require --helpfulness-run")
    if not args.reaggregate_from and (not args.resume or args.variant is not None):
        error = mode_option_error(args, args.variant or "multi_sample")
        if error:
            parser.error(error)
    return args


def run(args, *, client_factory=None, progress=None, preview=False):
    if args.reaggregate_from:
        return sampling_runner.run(
            args, project_root=PROJECT_ROOT, progress=progress, preview=preview,
        )
    saved = None
    variant = args.variant or "multi_sample"
    if args.resume:
        require(not preview, "Offline preview does not accept --resume")
        validate_run_id(args.run_id)
        saved = load_json(PROJECT_ROOT / "output/helpfulness_interaction" / args.run_id / "manifest.json")
        variant = saved.get("mode")
        require(variant in ("multi_sample", "self_reflection"), "Invalid run mode. Use a new run-id.")
        require(args.variant is None or args.variant == variant, "Resume variant conflicts")
        error = mode_option_error(args, variant)
        require(error is None, error)
    elif variant == "self_reflection":
        validate_run_id(args.run_id)
    if variant == "self_reflection":
        from helpfulness_interaction import reflection_runner
        return reflection_runner.run(
            args, project_root=PROJECT_ROOT, client_factory=client_factory,
            progress=progress, preview=preview, saved_manifest=saved,
        )
    return sampling_runner.run(
        args, project_root=PROJECT_ROOT, client_factory=client_factory,
        progress=progress, preview=preview,
    )


def main(argv=None, *, preview=False):
    try:
        args = parse_args(argv)
        progress = None if args.no_progress else lambda text: print(
            f"[Helpfulness interaction] {text}", file=sys.stderr, flush=True,
        )
        result = run(args, progress=progress, preview=preview)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(not preview and result["has_errors"])
    except Exception as error:  # noqa: BLE001 - Report CLI failures with a nonzero exit code.
        print(f"Helpfulness interaction failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
