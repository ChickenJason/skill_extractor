"""Durable per-query rounds: a completed pair is the only input to the next round."""

from copy import deepcopy

from common.skill_spans import parse_response_with_reconstruction
from bidirectional_interaction.prompts import (
    BRANCHES, build_prompt, canonical_prediction, messages_for, require,
)


def pair_complete(step):
    return all(step[branch]["status"] == "complete" for branch in BRANCHES)


class QueryState:
    def __init__(self, record, total_rounds, checkpoint=None):
        self.record, self.total_rounds = record, total_rounds
        self.rounds = [] if checkpoint is None else deepcopy(checkpoint["rounds"])
        if checkpoint is not None:
            require(type(checkpoint.get("idx")) is int and checkpoint["idx"] == record["idx"],
                    "Checkpoint idx differs")
        self._validate()

    def _validate(self):
        require(isinstance(self.rounds, list) and len(self.rounds) <= self.total_rounds,
                "Invalid checkpoint round count")
        require(self.record["eligible"] or not self.rounds, "Skipped source has interaction rounds")
        previous = {branch: self.record["branches"][branch]["prediction"] for branch in BRANCHES}
        sentence = self.record["sentence"]
        for number, step in enumerate(self.rounds, 1):
            require(isinstance(step, dict) and set(step) == {"round", *BRANCHES}
                    and type(step["round"]) is int and step["round"] == number,
                    "Invalid checkpoint round sequence")
            for branch in BRANCHES:
                slot = step[branch]
                require(isinstance(slot, dict) and set(slot) == {
                    "prompt", "status", "content", "prediction", "error"}, "Invalid branch checkpoint")
                require(slot["prompt"] == build_prompt(branch, sentence, number, self.total_rounds, previous),
                        "Frozen exchange prompt differs")
                status = slot["status"]
                require(status in ("pending", "complete", "request_error", "format_error"),
                        "Invalid checkpoint status")
                require(slot["content"] is None or isinstance(slot["content"], str), "Invalid response text")
                if status == "complete":
                    require(isinstance(slot["content"], str) and slot["error"] is None,
                            "Invalid successful checkpoint")
                    predicted, _ = parse_response_with_reconstruction("stage3", slot["content"], sentence)
                    require(predicted == canonical_prediction(sentence, slot["prediction"]),
                            "Checkpoint prediction differs from its response")
                else:
                    require(slot["prediction"] is None, "Unsuccessful checkpoint has a prediction")
                    if status == "pending":
                        require(slot["content"] is None and slot["error"] is None,
                                "Pending checkpoint contains a response or error")
                    else:
                        require(isinstance(slot["error"], dict) and all(
                            isinstance(slot["error"].get(key), str) for key in ("type", "message")),
                            "Failed checkpoint is missing error details")
            require(number == len(self.rounds) or pair_complete(step),
                    "A later round cannot precede completion of both branches")
            previous = {branch: step[branch]["prediction"] for branch in BRANCHES}

    @property
    def completed_rounds(self):
        return sum(pair_complete(step) for step in self.rounds)

    @property
    def status(self):
        if not self.record["eligible"]:
            return "skipped_source_invalid"
        if self.completed_rounds == self.total_rounds:
            return "complete"
        if self.rounds:
            statuses = {self.rounds[-1][branch]["status"] for branch in BRANCHES}
            for status in ("request_error", "format_error"):
                if status in statuses:
                    return status
        return "pending"

    def prepare_round(self):
        """Freeze both prompts together before either model is called."""
        if self.status in ("complete", "skipped_source_invalid"):
            return False
        if self.rounds and not pair_complete(self.rounds[-1]):
            return False
        previous = ({branch: self.rounds[-1][branch]["prediction"] for branch in BRANCHES}
                    if self.rounds else
                    {branch: self.record["branches"][branch]["prediction"] for branch in BRANCHES})
        number = len(self.rounds) + 1
        step = {"round": number}
        for branch in BRANCHES:
            step[branch] = {
                "prompt": build_prompt(branch, self.record["sentence"], number, self.total_rounds, previous),
                "status": "pending", "content": None, "prediction": None, "error": None,
            }
        self.rounds.append(step)
        return True

    def messages(self, branch):
        return messages_for(self.record, self.rounds, branch)

    def accept(self, branch, result):
        require(self.rounds[-1][branch]["status"] != "complete", "Cannot replace a successful branch")
        self.rounds[-1][branch].update(deepcopy(result))

    def checkpoint(self):
        return {"idx": self.record["idx"], "rounds": deepcopy(self.rounds)}

    def prediction(self, branch):
        return self.rounds[-1][branch]["prediction"] if self.status == "complete" else None

    def status_record(self):
        current = self.rounds[-1] if self.rounds else {}
        return {
            "idx": self.record["idx"], "status": self.status,
            "completed_rounds": self.completed_rounds,
            "current_round": len(self.rounds) if self.rounds else None,
            "branches": {branch: {"status": current[branch]["status"], "error": current[branch]["error"]}
                         if current else {"status": self.record["branches"][branch]["status"],
                                          "error": self.record["branches"][branch]["error"]}
                         for branch in BRANCHES},
            "agrees": (self.prediction("trf") == self.prediction("helpfulness"))
                      if self.status == "complete" else None,
        }
