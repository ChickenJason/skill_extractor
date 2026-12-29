"""Current snapshot and stage checkpoint format shared by both reflection branches."""

import json

from common.io_utils import require
from common.skill_spans import canonical_prediction, parse_stage3_with_annotation
from common.reflection_render import render_reflection_messages, valid_usage_counts
from common.run_contract import REFLECTION_STAGES


def workspace_line(stage, payload):
    return f"{stage}: {json.dumps(payload, ensure_ascii=False, sort_keys=True)}"


def validate_task_fields(task):
    require(isinstance(task, dict) and task.keys() == set(REFLECTION_STAGES)
            and all(isinstance(text, str) and text.strip() for text in task.values()),
            "Invalid frozen reflection prompts")


def validate_reflection_metadata(manifest, *, mixed=False):
    """Check what the next write will use. Historical usage entries are append-only."""
    usage = manifest.get("reflection_usage") if mixed else manifest
    require(isinstance(usage, dict) and isinstance(usage.get("usage_requests"), list),
            "Missing reflection usage records")
    require(valid_usage_counts(usage.get("usage_all_attempts")), "Invalid reflection usage totals")


def _json_object(content):
    try:
        value = json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _stage3_payload(content):
    value = _json_object(content)
    if not value or set(value) != {"annotated_sentence"} or not isinstance(value["annotated_sentence"], str):
        return None
    return value


class TwoStageReflection:
    """Stage progression depends only on committed responses and frozen tasks."""

    def __init__(self, record, rounds, checkpoint, *, scheduled, baseline, history_key, read_stage2,
                 validate_tasks=None):
        self.record, self.rounds = record, rounds
        self.scheduled = scheduled
        self.responses, self.stage3_prompts = [], []
        self.status = self.scheduled if self.scheduled != "pending" or rounds else "complete"
        self.error = None
        self.prediction = baseline if self.status != "pending" else None
        require(isinstance(record.get("reflection_prefix"), str)
                and isinstance(record.get("reflection_prompts"), list)
                and isinstance(record.get(history_key), list), "Invalid reflection snapshot")
        self._prefix = record["reflection_prefix"]
        tasks = record["reflection_prompts"]
        active = self.scheduled == "pending" and rounds
        if active:
            history = record[history_key]
            require(len(history) in (4, 6) and all(
                isinstance(msg, dict) and msg.get("role") == ("user", "assistant")[i % 2]
                and isinstance(msg.get("content"), str) for i, msg in enumerate(history)
            ), "Invalid frozen reflection conversation")
            require(self._prefix.strip(), "Missing frozen reflection prefix")
            require(len(tasks) == rounds, "Missing frozen reflection prompts")
        if validate_tasks is not None:
            validate_tasks(record, tasks)
        elif active:
            for row in tasks:
                validate_task_fields(row)
        if checkpoint is not None:
            self._restore(checkpoint)
        self._workspace_lines = {}
        if self.has_pending():
            self._initialize_workspace(record[history_key], read_stage2, baseline)

    def _initialize_workspace(self, history, read_stage2, _baseline):
        """Read each stage's latest usable reply once, only at startup or resume."""
        # Both baseline message layouts end with the evidence and annotation exchanges.
        baseline = history[-3::2]
        for offset, (stage, parser) in enumerate(zip(REFLECTION_STAGES, (read_stage2, _stage3_payload))):
            positions = range(offset, len(self.responses), len(REFLECTION_STAGES))
            if positions:
                payload = parser(self.responses[positions[-1]])
                require(payload is not None, f"Invalid saved Stage {stage[-1]} response")
            else:
                payload = parser(baseline[offset]["content"])
            self._update_workspace(stage, payload)

    def _update_workspace(self, stage, payload):
        if payload is not None:
            self._workspace_lines[stage] = workspace_line(stage, payload)

    def _restore(self, checkpoint):
        record, rounds = self.record, self.rounds
        require(set(checkpoint) == {"idx", "responses", "stage3_prompts", "status", "error", "prediction"}
                and checkpoint["idx"] == record["idx"], "Invalid reflection checkpoint fields")
        self.responses = checkpoint["responses"]
        require(isinstance(self.responses, list) and all(isinstance(r, str) for r in self.responses)
                and len(self.responses) <= len(REFLECTION_STAGES) * rounds, "Invalid reflection checkpoint position")
        self.stage3_prompts = checkpoint["stage3_prompts"]
        completed_stage2 = (len(self.responses) + 1) // len(REFLECTION_STAGES)
        require(isinstance(self.stage3_prompts, list) and len(self.stage3_prompts) == completed_stage2
                and all(isinstance(text, str) and text.strip() for text in self.stage3_prompts),
                "Missing saved Stage 3 prompt for completed Stage 2")
        baseline = self.prediction
        self.status, self.prediction = checkpoint["status"], checkpoint["prediction"]
        self.error = checkpoint["error"]
        if self.status in ("request_error", "format_error"):
            require(isinstance(self.error, dict) and set(self.error) == {"stage", "type", "message"}
                    and self.error["stage"] == REFLECTION_STAGES[len(self.responses) % len(REFLECTION_STAGES)]
                    and all(isinstance(v, str) for v in self.error.values()), "Invalid reflection error")
        else:
            require(self.error is None, "Unexpected reflection error")
        if self.scheduled != "pending" or not rounds:
            expected = self.scheduled if self.scheduled != "pending" else "complete"
            if self.prediction is not None:
                canonical_prediction(record["sentence"], self.prediction)
            require(self.status == expected and not self.responses and self.prediction == baseline,
                    "Invalid unchanged reflection prediction")
        elif len(self.responses) == len(REFLECTION_STAGES) * rounds:
            sentence = record["sentence"]
            expected, _, _ = parse_stage3_with_annotation(self.responses[-1], sentence)
            require(self.status == "complete" and canonical_prediction(sentence, self.prediction)
                    == self.prediction == expected, "Invalid final reflection prediction")
        else:
            require(self.status in ("pending", "request_error", "format_error")
                    and self.prediction is None, "Invalid unfinished checkpoint")

    def workspace(self):
        return "\n".join(self._workspace_lines[s] for s in REFLECTION_STAGES if s in self._workspace_lines)

    def has_pending(self):
        return self.scheduled == "pending" and self.status != "complete"

    def next_prompt(self):
        if not self.has_pending():
            return None
        number, offset = divmod(len(self.responses), len(REFLECTION_STAGES))
        tasks = self.record["reflection_prompts"][number]
        stage = REFLECTION_STAGES[offset]
        task = self.stage3_prompts[number] if stage == "stage3" else tasks[stage]
        prompt = {
            "idx": self.record["idx"], "sentence": self.record["sentence"],
            "round": number + 1, "stage": stage,
            "messages": render_reflection_messages(
                self._prefix, self.workspace(), task,
            ),
        }
        if stage == "stage2":
            prompt["stage3_template"] = tasks["stage3"]
        return prompt

    def accept(self, result):
        if result["status"] == "complete":
            stage = REFLECTION_STAGES[len(self.responses) % len(REFLECTION_STAGES)]
            self._update_workspace(stage, result["workspace_payload"])
            if stage == "stage2":
                self.stage3_prompts.append(result["stage3_prompt"])
            self.responses.append(result["content"])
            self.status = "complete" if len(self.responses) == len(REFLECTION_STAGES) * self.rounds else "pending"
            self.prediction = result["prediction"] if self.status == "complete" else None
            self.error = None
        else:
            self.status, self.error = result["status"], result["error"]
            self.prediction = None

    def checkpoint(self):
        return {"idx": self.record["idx"], "responses": self.responses,
                "stage3_prompts": self.stage3_prompts, "status": self.status,
                "error": self.error, "prediction": self.prediction}
