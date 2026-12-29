"""Freeze private prefixes, interaction tasks and first-round workspaces without online calls."""

from pathlib import Path
import sys

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from bidirectional_interaction.runner import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(preview=True))
