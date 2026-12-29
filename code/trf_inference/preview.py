"""Build TRF prompt records offline without calling Qwen or touching online runs."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from common.inference_lifecycle import inference_main, preview_inference
from trf_inference.runner import _prompt_records, load_inputs, parse_args  # noqa: E402


def run(args):
    return preview_inference(
        PROJECT_ROOT, args, "trf", load_inputs=load_inputs, generate=_prompt_records,
    )


def main(argv=None):
    return inference_main(argv, "TRF", parse_args, run, preview=True)


if __name__ == "__main__":
    raise SystemExit(main())
