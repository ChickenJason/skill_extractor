"""Single-writer incremental checkpoints for inference, reflection and independent sampling."""

from contextlib import contextmanager
import json
from time import perf_counter

from common.concurrent_executor import defer_ctrl_c
from common.io_utils import append_jsonl

UPDATES = "checkpoint_updates.jsonl"


def replay_updates(root, apply):
    """Only newline-terminated records count. A final UTF-8 sequence may be torn."""
    path = root / UPDATES
    if not path.exists():
        return
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            if not line.endswith(b"\n"):
                break
            try:
                update = json.loads(line)
                if not isinstance(update, dict):
                    raise ValueError("Expected a checkpoint object")
                apply(update)
            except (ValueError, KeyError, IndexError, TypeError) as error:
                raise ValueError(f"Invalid {UPDATES} line {number}: {error}") from error


class CheckpointLog:
    """Append before advancing in memory. Never merge or append past a failed commit."""

    def __init__(self, root, *, filename=UPDATES, append=None):
        self.path = root / filename
        self._append = append if append is not None else append_jsonl
        self.writes = 0
        self.seconds = 0.0
        self.clean = True

    def metrics(self):
        return {"checkpoint_writes": self.writes, "checkpoint_seconds": round(self.seconds, 3)}

    @contextmanager
    def commit(self, update):
        with defer_ctrl_c():
            if not self.clean:
                # A custom interrupt may have torn the previous append. Stop draining.
                raise KeyboardInterrupt()
            self.clean = False
            started = perf_counter()
            self._append(self.path, update)
            self.seconds += perf_counter() - started
            self.writes += 1
            yield
            self.clean = True

    @contextmanager
    def compact_on_exit(self, compact):
        """Unexpected exceptions leave the durable prefix untouched for resume."""
        try:
            yield
        except KeyboardInterrupt:
            if self.clean:
                compact(interrupted=True)
            raise
        else:
            compact(interrupted=False)
