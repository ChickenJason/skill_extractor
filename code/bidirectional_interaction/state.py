"""Durable per-query rounds: a completed pair is the only input to the next round."""

from common.io_utils import require
from common.skill_spans import canonical_prediction

from bidirectional_interaction.prompts import BRANCHES, build_workspaces, render_messages
from bidirectional_interaction.revision import (
    WORKSPACES,
    build_revision_workspaces,
    render_task_for_workspace,
    validate_bidirectional_revision_config,
    validate_bidirectional_revision_pack,
    validate_interaction_task_layout,
)


class QueryState:
    def __init__(self, record, total_rounds, checkpoint=None, *, identity,
                 workspace_strategy="latest", revision_pack=None, revision_config=None):
        require(workspace_strategy in WORKSPACES, "Unknown interaction workspace")
        if workspace_strategy == "revision_focus":
            validate_bidirectional_revision_pack(revision_pack)
            validate_bidirectional_revision_config({
                "interaction_workspace": workspace_strategy, "revision_memory": revision_config,
            })
        else:
            require(revision_pack is None and revision_config is None,
                    "Unexpected revision inputs for latest workspace")
        self.workspace_strategy = workspace_strategy
        self.revision_pack, self.revision_config = revision_pack, revision_config
        self.identity = identity
        self.record, self.total_rounds = record, total_rounds
        self.rounds = []
        if checkpoint is not None:
            self._restore(checkpoint)
        self._update_progress()

    def _restore(self, checkpoint):
        """Only the last round can still be in flight. Earlier results are committed."""
        idx = self.record["idx"]
        require(set(checkpoint) == {"idx", "rounds"} and checkpoint["idx"] == idx,
                f"Invalid interaction checkpoint idx={idx}")
        # The loader has already matched the two unique idx maps.
        self.rounds = checkpoint.get("rounds")
        require(isinstance(self.rounds, list) and len(self.rounds) <= self.total_rounds
                and bool(self.rounds) == self.record["eligible"], f"Invalid round count idx={idx}")
        if not self.rounds:
            return

        current, number = self.rounds[-1], len(self.rounds)
        require(isinstance(current, dict) and type(current.get("round")) is int
                and current["round"] == number and type(current.get("source_round")) is int
                and current["source_round"] == number - 1, f"Invalid current round idx={idx}")
        for branch in BRANCHES:
            self._validate_slot(current.get(branch), branch)

    def _validate_slot(self, slot, branch):
        location = f"idx={self.record['idx']} round={len(self.rounds)} {branch}"
        require(isinstance(slot, dict) and slot.get("status") in
                ("pending", "complete", "request_error", "format_error"),
                f"Invalid branch status {location}")
        prediction = slot.get("prediction")
        if slot["status"] == "complete":
            try:
                require(canonical_prediction(self.record["sentence"], prediction) == prediction,
                        "Unexpected prediction fields")
            except ValueError as exc:
                raise ValueError(f"Invalid prediction {location}: {exc}") from exc
        else:
            require(prediction is None and isinstance(slot.get("workspace"), str)
                    and slot["workspace"].strip(), f"Invalid pending workspace or prediction {location}")

    def _update_progress(self):
        # A new round can start only after a complete pair. No history scan is needed.
        statuses = {self.rounds[-1][b]["status"] for b in BRANCHES} if self.rounds else set()
        incomplete = bool(statuses) and statuses != {"complete"}
        self.completed_rounds = len(self.rounds) - int(incomplete)
        if not self.record["eligible"]:
            self.status = "skipped_source_invalid"
        elif self.completed_rounds == self.total_rounds:
            self.status = "complete"
        elif incomplete:
            self.status = next((s for s in ("request_error", "format_error") if s in statuses), "pending")
        else:
            self.status = "pending"

    def _revision_task(self, branch, workspace):
        return render_task_for_workspace(
            self.record["branches"][branch]["task"], workspace, self.revision_pack,
            sentence=self.record["sentence"], config=self.revision_config)

    def preflight(self) -> None:
        """Check reusable inputs before recovery writes, without reading earlier rounds."""
        if (self.workspace_strategy != "revision_focus" or not self.record["eligible"]
                or self.status == "complete"):
            return
        for branch in BRANCHES:
            validate_interaction_task_layout(self.record["branches"][branch]["task"])
        if self.rounds:
            current = self.rounds[-1]
            for branch in BRANCHES:
                if current[branch]["status"] != "complete":
                    self._revision_task(branch, current[branch]["workspace"])

    def prepare_round(self, workspaces=None) -> bool:
        """Freeze both views of the last completed pair before either model is called."""
        if self.status != "pending" or len(self.rounds) != self.completed_rounds:
            return False
        number = self.completed_rounds + 1
        if workspaces is not None:
            if self.workspace_strategy == "revision_focus":
                for branch in BRANCHES:
                    self._revision_task(branch, workspaces[branch])
        elif self.workspace_strategy == "revision_focus":
            workspaces = build_revision_workspaces(
                self.record["sentence"], number, self.total_rounds, self.record["branches"],
                self.rounds, self.revision_pack, config=self.revision_config)
        else:
            source = self.rounds[-1] if self.rounds else self.record["branches"]
            workspaces = build_workspaces(self.record["sentence"], number, self.total_rounds, source)
        step = {"round": number, "source_round": number - 1}
        for branch in BRANCHES:
            step[branch] = {
                "workspace": workspaces[branch], "status": "pending", "content": None,
                "prediction": None, "error": None, "usage_attempts": [],
            }
        # Starting a pending pair leaves the completed count and status unchanged.
        self.rounds.append(step)
        return True

    def messages(self, branch) -> list[dict]:
        source = self.record["branches"][branch]
        workspace = self.rounds[-1][branch]["workspace"]
        task = source["task"]
        if self.workspace_strategy == "revision_focus":
            task = self._revision_task(branch, workspace)
        return render_messages(source["prefix"], workspace, task)

    def accept(self, branch, result):
        slot = self.rounds[-1][branch]
        require(slot["status"] != "complete", "Cannot replace a successful branch")
        slot["usage_attempts"].append({"status": result["status"], "usage": result["usage"]})
        for key in ("status", "content", "prediction", "error"):
            slot[key] = result[key]
        self._update_progress()

    def replay(self, update):
        """Apply an unfinished run's log once, even if compaction was interrupted."""
        number = update["round"]
        require(type(number) is int and 1 <= number <= self.total_rounds and self.record["eligible"],
                "Invalid update round")
        if number <= self.completed_rounds:
            return
        if "workspaces" in update:
            if number == len(self.rounds):
                return  # Already included in the snapshot.
            views = update["workspaces"]
            require(number == len(self.rounds) + 1 and isinstance(views, dict)
                    and all(isinstance(views.get(b), str) and views[b].strip() for b in BRANCHES),
                    "Invalid frozen workspaces")
            require(self.prepare_round(views), "Previous pair is incomplete")
            return

        branch, attempt = update["branch"], update["attempt"]
        require(number == len(self.rounds) and branch in BRANCHES
                and type(attempt) is int and attempt > 0, "Invalid branch update")
        slot = self.rounds[-1][branch]
        committed = len(slot["usage_attempts"])
        if attempt <= committed:
            return  # Snapshot replacement succeeded before the log was removed.
        result = update["result"]
        require(attempt == committed + 1 and isinstance(result, dict)
                and result.get("status") != "pending", "Invalid attempt or result")
        self._validate_slot({**result, "workspace": slot["workspace"]}, branch)
        self.accept(branch, result)

    def checkpoint(self):
        return {"idx": self.record["idx"], "rounds": self.rounds}

    def prediction(self, branch):
        return self.rounds[-1][branch]["prediction"] if self.status == "complete" else None

    def status_record(self):
        current = self.rounds[-1] if self.rounds else self.record["branches"]
        return {
            "idx": self.record["idx"], "status": self.status,
            "completed_rounds": self.completed_rounds,
            "current_round": len(self.rounds) or None,
            "branches": {b: {"status": current[b]["status"], "error": current[b].get("error")}
                         for b in BRANCHES},
            "agrees": (current["trf"]["prediction"] == current["helpfulness"]["prediction"])
                      if self.status == "complete" else None,
        }
