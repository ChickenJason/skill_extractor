"""Bounded annotation history shared by the two self-reflection branches."""

from collections import deque

from common.io_utils import require
from common.reflection_render import render_reflection_messages
from common.reflection_state import workspace_line
from common.revision_memory import annotation_snapshot, build_revision_memory
from common.revision_prompts import render_round, validate_revision_pack, validate_task_layout
from common.run_contract import REVISION_WINDOW
from common.skill_spans import parse_stage3_with_annotation


def _saved_evidence_line(baseline, responses, number, read_stage2):
    content = responses[2 * number - 2] if number else baseline[-3]["content"]
    evidence = read_stage2(content)
    require(evidence is not None or number == 0, "Invalid saved Stage 2 response")
    return workspace_line("stage2", evidence) if evidence is not None else None


def _revision_inputs(sentence, responses, committed, baseline, baseline_prediction, read_stage2):
    """Rebuild just the visible workspace and annotation window at this response count."""
    completed, offset = divmod(committed, 2)
    evidence_line = _saved_evidence_line(baseline, responses, completed + offset, read_stage2)
    history = deque(maxlen=REVISION_WINDOW + 1)
    for number in range(max(0, completed - REVISION_WINDOW), completed + 1):
        content = responses[2 * number - 1] if number else baseline[-1]["content"]
        prediction, _, annotation = parse_stage3_with_annotation(content, sentence)
        snapshot = annotation_snapshot(number, sentence, prediction)
        if number == 0:
            require(snapshot == annotation_snapshot(0, sentence, baseline_prediction),
                    "Baseline Stage 3 differs from published prediction")
        history.append(snapshot)
    # The last decoded answer preserves the model's exact annotation, including allowed repairs.
    lines = {"stage3": workspace_line("stage3", annotation)}
    if evidence_line is not None:
        lines["stage2"] = evidence_line
    return history, lines


def _revision_workspace(lines, memory_line):
    return "\n".join(filter(None, (lines.get("stage2"), lines.get("stage3"), memory_line)))


def _revision_view(record, history, completed, pack, budget, *, audit=None):
    tasks = record["reflection_prompts"][completed]
    candidates = build_revision_memory(record["sentence"], history) if completed else []
    return render_round(tasks, candidates, pack, budget, audit=audit)


def _check_stage3_task(saved, expected):
    require(saved == expected, "Saved Stage 3 task differs from frozen revision input")


class RevisionWorkspaceMixin:
    """Cache only the inputs that stay constant across the two requests of a round."""

    rating_output = None

    @classmethod
    def task_validator(cls):
        """Keep validation local to one snapshot, including TRF records shared across groups."""
        checked_layouts = set()
        checked_records = {}

        def validate_tasks(record, tasks):
            idx = record["idx"]
            if checked_records.get(idx) is record:
                return
            rating = cls.rating_output(record) if cls.rating_output and tasks else None
            for task in tasks:
                validate_task_layout(task, checked=checked_layouts, rating_output=rating)
            checked_records[idx] = record

        return validate_tasks

    def __init__(self, *args, pack, budget, validate_tasks=None, **kwargs):
        super().__init__(*args, validate_tasks=validate_tasks or self.task_validator(), **kwargs)
        if self.has_pending():
            self.pack, self.budget = pack, budget
            self._view = None

    @classmethod
    def prepare(cls, record, *args, group_name, checkpoint, pack, budget, validate_tasks=None):
        """Validate pending work before either runner can publish or repair files."""
        try:
            state = cls(record, *args, checkpoint=checkpoint, pack=pack, budget=budget,
                        validate_tasks=validate_tasks)
            if state.has_pending():
                state.preflight()
            return state
        except ValueError as error:
            replies = checkpoint.get("responses") if checkpoint else None
            n = len(replies) if isinstance(replies, list) else 0
            raise ValueError(f"{group_name} idx={record['idx']} round={n // 2 + 1} "
                             f"stage{2 + n % 2}: {error}") from error

    def _initialize_workspace(self, history, read_stage2, baseline):
        self.history, self._workspace_lines = _revision_inputs(
            self.record["sentence"], self.responses, len(self.responses), history, baseline, read_stage2)

    def round_view(self):
        if self._view is None:
            self._view = _revision_view(self.record, self.history, len(self.responses) // 2,
                                        self.pack, self.budget)
        return self._view

    def preflight(self):
        """Check even an empty-memory retry before any recovery file is written."""
        k, offset = divmod(len(self.responses), 2)
        _, _, task3 = self.round_view()
        if offset:
            _check_stage3_task(self.stage3_prompts[k], task3)

    def workspace(self):
        line = self.round_view()[0] if self.has_pending() else ""
        return _revision_workspace(self._workspace_lines, line)

    def next_prompt(self):
        prompt = super().next_prompt()
        if prompt is None:
            return None
        _, task2, task3 = self.round_view()
        if prompt["stage"] == "stage2":
            prompt["messages"][-1]["content"] = task2
            prompt["stage3_template"] = task3
        else:
            # The parent uses the committed task. Never reinsert the review block.
            _check_stage3_task(prompt["messages"][-1]["content"], task3)
        return prompt

    def accept(self, result):
        number, offset = divmod(len(self.responses), 2)
        super().accept(result)
        if offset and result["status"] == "complete":
            self._view = None
            if self.has_pending():
                self.history.append(annotation_snapshot(number + 1, self.record["sentence"],
                                                        result["prediction"]))
            else:
                self.history.clear()


def explain_revision_round(record, responses, round_number, pack, budget, *, baseline,
                           baseline_prediction, read_stage2, rating_output=None, stage3_prompts=None):
    """Rebuild a single round from frozen input without consuming its answer or later replies."""
    validate_revision_pack(pack)
    require(type(round_number) is int and 1 <= round_number <= len(record["reflection_prompts"]),
            "Unknown revision round")
    k = round_number - 1
    require(len(responses) >= 2 * k, "Previous revision round is incomplete")
    validate_task_layout(record["reflection_prompts"][k], rating_output=rating_output)
    history, lines = _revision_inputs(record["sentence"], responses, 2 * k, baseline,
                                      baseline_prediction, read_stage2)
    audit = {}
    line, task2, task3 = _revision_view(record, history, k, pack, budget, audit=audit)
    prefix = record["reflection_prefix"]
    audit["stage2_messages"] = render_reflection_messages(prefix, _revision_workspace(lines, line), task2)
    audit["stage3_task"] = task3
    if len(responses) > 2 * k:
        if stage3_prompts is not None:
            _check_stage3_task(stage3_prompts[k] if len(stage3_prompts) > k else None, task3)
        lines["stage2"] = _saved_evidence_line(baseline, responses, round_number, read_stage2)
        audit["stage3_messages"] = render_reflection_messages(prefix, _revision_workspace(lines, line), task3)
    return audit
