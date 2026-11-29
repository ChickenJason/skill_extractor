"""Minimal current checkpoints for three-stage reflection."""

from copy import deepcopy

from common.io_utils import atomic_write_jsonl, read_jsonl
from trf_interaction.core import STAGES, build_reflection_prompts, schedule
from trf_interaction.sources import require


def freeze_prompts(records, rounds):
    for record in records:
        record["reflection_prompts"] = [build_reflection_prompts(record, number)
            for number in range(1, rounds + 1)] if record["trf_eligible"] else []


class ReflectionState:
    def __init__(self, record, group, rounds, checkpoint=None):
        self.record, self.rounds = record, rounds
        self.scheduled = schedule(record, group)
        self.responses = []
        self.status = self.scheduled if self.scheduled != "pending" or rounds else "complete"
        self.error = None
        self.prediction = record["trf"]["prediction"] if self.status != "pending" else None
        if checkpoint is not None:
            self.responses = checkpoint["responses"]
            require(isinstance(self.responses, list) and all(isinstance(r, str) for r in self.responses)
                    and len(self.responses) <= 3 * rounds, "Invalid reflection checkpoint position")
            self.status, self.error, self.prediction = (checkpoint[k] for k in ("status", "error", "prediction"))
            if self.scheduled != "pending":
                require(self.status == self.scheduled and not self.responses, "Checkpoint for skipped query")
            elif len(self.responses) == 3 * rounds:
                require(self.status == "complete" and isinstance(self.prediction, dict), "Incomplete final checkpoint")
            else:
                require(self.status in ("pending", "request_error", "format_error")
                        and self.prediction is None, "Invalid unfinished checkpoint")
        if self.scheduled == "pending":
            require(len(record["reflection_prompts"]) == rounds, "Missing frozen reflection prompts")
        self.history = deepcopy(record["trf_history"])
        for position, content in enumerate(self.responses):
            self.history.extend([{"role": "user", "content": self._prompt(position)},
                                 {"role": "assistant", "content": content}])

    def _prompt(self, position):
        number, offset = divmod(position, 3)
        return self.record["reflection_prompts"][number][STAGES[offset]]

    def next_prompt(self):
        if self.scheduled != "pending" or self.status == "complete":
            return None
        number, offset = divmod(len(self.responses), 3)
        return {"idx": self.record["idx"], "sentence": self.record["sentence"],
                "round": number + 1, "stage": STAGES[offset],
                "messages": self.history + [{"role": "user", "content": self._prompt(len(self.responses))}]}

    def accept(self, result):
        if result["status"] == "complete":
            self.history = self.next_prompt()["messages"] + [{"role": "assistant", "content": result["content"]}]
            self.responses.append(result["content"])
            self.status = "complete" if len(self.responses) == 3 * self.rounds else "pending"
            self.prediction = result["prediction"] if self.status == "complete" else None
            self.error = None
        else:
            self.status, self.error = result["status"], result["error"]

    def checkpoint(self):
        return {"idx": self.record["idx"], "responses": self.responses,
                "status": self.status, "error": self.error, "prediction": self.prediction}


def load_states(root, records, group, rounds):
    path = root / group / "checkpoints.jsonl"
    require(path.is_file(), f"Missing reflection checkpoint: {group}")
    rows = read_jsonl(path)
    saved = {r["idx"]: r for r in rows}
    require(len(saved) == len(rows) and set(saved) == {r["idx"] for r in records},
            "Reflection checkpoint queries differ from frozen inputs")
    return {r["idx"]: ReflectionState(r, group, rounds, saved[r["idx"]]) for r in records}


def save_states(root, group, states):
    # The checkpoint commits first; outputs can always be rebuilt after interruption.
    atomic_write_jsonl(root / group / "checkpoints.jsonl", [s.checkpoint() for s in states.values()])
    atomic_write_jsonl(root / group / "predictions.jsonl", [
        {"idx": s.record["idx"], "sentence": s.record["sentence"], "prediction": s.prediction}
        for s in states.values()])
    atomic_write_jsonl(root / group / "statuses.jsonl", [
        {"idx": s.record["idx"], "status": s.status, "error": s.error} for s in states.values()])


def has_errors(states):
    return any(s.status in ("pending", "request_error", "format_error") for s in states.values())

