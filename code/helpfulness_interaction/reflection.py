"""Helpfulness reflection prompts and minimal stage-level checkpoints."""

import json

from common.io_utils import require
from common.prompt_templates import render_template
from common.reflection_checkpoints import load_groups
from common.reflection_state import TwoStageReflection
from common.revision_reflection import RevisionWorkspaceMixin, explain_revision_round as _explain_round
from common.skill_prompts import NO_EXAMPLES, REFLECTION_STAGE3_OUTPUT, reflection_context
from helpfulness_inference.core import MAX_REASON_WORDS, parse_stage2, validate_reason_limit
from trf_interaction.AskQwen_interaction import run_reflection_step as request_step

GROUP = "self_reflection_all"


def build_reflection_prefix(record):
    blocks = [
        render_template(
            __file__, "reflection_example", number=example["example_id"],
            sentence_json=json.dumps(example["sentence"], ensure_ascii=False),
            skills_json=json.dumps(example["skills"], ensure_ascii=False),
        )
        for example in record["examples"]
    ]
    return render_template(
        __file__, "reflection_prefix", context=reflection_context(record),
        examples="\n".join(blocks) or NO_EXAMPLES,
        sentence_json=json.dumps(record["sentence"], ensure_ascii=False),
    )


def freeze_prompts(record, rounds):
    record["max_reason_words"] = MAX_REASON_WORDS
    record["reflection_prefix"] = build_reflection_prefix(record) if record["eligible"] and rounds else ""
    record["reflection_prompts"] = []
    if not record["eligible"] or not rounds:
        return
    count = len(record["examples"])
    rating_format = (
        render_template(__file__, "reflection_stage2_output", example_count=count,
                        max_reason_words=MAX_REASON_WORDS)
        if count else render_template(__file__, "reflection_stage2_output_empty")
    )
    for number in range(1, rounds + 1):
        record["reflection_prompts"].append({
            "stage2": render_template(
                __file__, "reflection_stage2", round_number=number, rating_format=rating_format,
            ) + "\n",
            "stage3": render_template(__file__, "reflection_stage3", round_number=number,
                                      output=REFLECTION_STAGE3_OUTPUT) + "\n",
        })


def run_reflection_step(client, prompt, generation, *, secrets=None):
    return request_step(client, prompt, generation, secrets=secrets,
                        read_stage2=lambda content: parse_stage2(content, prompt["examples"]))


def _validate_examples(record):
    require(isinstance(record.get("examples"), list), "Missing frozen Helpfulness examples")
    validate_reason_limit(record)


class ReflectionState(TwoStageReflection):
    def __init__(self, record, rounds, checkpoint=None, *, validate_tasks=None):
        _validate_examples(record)
        super().__init__(record, rounds, checkpoint,
                         scheduled="pending" if record["eligible"] else "skipped_source_invalid",
                         baseline=record["baseline_prediction"], history_key="history",
                         read_stage2=lambda content: parse_stage2(content, record["examples"]),
                         validate_tasks=validate_tasks)

    def next_prompt(self):
        prompt = super().next_prompt()
        if prompt is not None and prompt["stage"] == "stage2":
            prompt["examples"] = self.record["examples"]
        return prompt


def rating_output(record):
    """Identify the frozen output line without rendering the current disk template."""
    examples = record["examples"]
    if not examples:
        return ('Return only JSON: {"helpfulness":[]}.',)
    require(all(isinstance(example, dict) and type(example.get("example_id")) is int
                and example["example_id"] == i for i, example in enumerate(examples, 1)),
            "Invalid frozen Helpfulness example IDs")
    return ("Return only JSON with exactly helpfulness.", f" 1 through {len(examples)} exactly once",
            "example_id (integer)", "score (integer 1 to 5)", "reason (",
            f"at most {MAX_REASON_WORDS} words")


class RevisionReflectionState(RevisionWorkspaceMixin, ReflectionState):
    """Keep all current ratings and add only changes to the target annotation."""

    rating_output = staticmethod(rating_output)


def explain_revision_round(record, responses, round_number, pack, budget, *, stage3_prompts=None):
    """Reconstruct the two inputs without exposing later ratings or annotations."""
    _validate_examples(record)
    return _explain_round(record, responses, round_number, pack, budget,
                          baseline=record["history"], baseline_prediction=record["baseline_prediction"],
                          read_stage2=lambda content: parse_stage2(content, record["examples"]),
                          rating_output=rating_output(record), stage3_prompts=stage3_prompts)


def prepare_states(records, rounds, manifest, *, saved=None, revision_pack=None):
    settings = manifest["settings"]
    revision = settings.get("reflection_workspace", "latest") == "revision_focus"
    states = {}
    validate_tasks = RevisionReflectionState.task_validator() if revision else None
    for record in records:
        idx = record["idx"]
        checkpoint = saved[idx] if saved is not None else None
        if revision:
            states[idx] = RevisionReflectionState.prepare(
                record, rounds, group_name=GROUP, checkpoint=checkpoint,
                pack=revision_pack, budget=settings["revision_memory"]["budget"],
                validate_tasks=validate_tasks)
        else:
            states[idx] = ReflectionState(record, rounds, checkpoint)
    return states


def load_states(root, records, rounds, manifest, *, revision_pack=None):
    saved = load_groups(root, manifest, records, [GROUP])[GROUP]
    return prepare_states(records, rounds, manifest, saved=saved, revision_pack=revision_pack)
