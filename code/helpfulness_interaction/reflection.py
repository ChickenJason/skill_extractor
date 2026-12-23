"""Helpfulness reflection prompts and minimal stage-level checkpoints."""

import json

from common.failed_responses import format_failure
from common.io_utils import require
from common.prompt_templates import render_template
from common.reflection_checkpoints import load_groups
from common.reflection_state import ThreeStageReflection
from common.skill_prompts import NO_EXAMPLES, build_reflection_stage1_prompt
from helpfulness_inference.core import MAX_REASON_WORDS, parse_stage2
from trf_interaction.AskQwen_interaction import run_reflection_step as run_step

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
        __file__, "reflection_prefix", examples="\n".join(blocks) or NO_EXAMPLES,
        sentence_json=json.dumps(record["sentence"], ensure_ascii=False),
    )


def freeze_prompts(record, rounds):
    record["max_reason_words"] = MAX_REASON_WORDS
    record["reflection_prefix"] = build_reflection_prefix(record)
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
            "stage1": build_reflection_stage1_prompt(number),
            "stage2": render_template(
                __file__, "reflection_stage2", round_number=number, rating_format=rating_format,
            ) + "\n",
            "stage3": render_template(__file__, "reflection_stage3", round_number=number) + "\n",
        })


def run_reflection_step(client, prompt, generation, *, secrets=None):
    # The TRF step already handles requests, raw text and the common Stage 3 parser.
    result = run_step(client, prompt, generation, secrets=secrets)
    if result["status"] == "complete" and prompt["stage"] == "stage2":
        try:
            result["workspace_payload"] = parse_stage2(
                result["content"], prompt["examples"],
                max_reason_words=prompt.get("max_reason_words", MAX_REASON_WORDS),
            )
            result["stage3_prompt"] = prompt["stage3_template"]
        except (ValueError, TypeError, KeyError) as error:
            return format_failure("stage2", error, result["content"], secrets)
    return result


class ReflectionState(ThreeStageReflection):
    def __init__(self, record, rounds, checkpoint=None):
        require(isinstance(record.get("examples"), list), "Missing frozen Helpfulness examples")

        def read_stage2(content, limit=record.get("max_reason_words")):
            try:
                return parse_stage2(content, record["examples"], max_reason_words=limit)
            except (ValueError, TypeError, KeyError):
                return None

        super().__init__(record, rounds, checkpoint,
                         scheduled="pending" if record["eligible"] else "skipped_source_invalid",
                         baseline=record["baseline_prediction"], history_key="history",
                         read_stage2=read_stage2,
                         # A trusted baseline can predate this reflection run's word limit.
                         read_baseline_stage2=lambda content: read_stage2(content, None))

    def next_prompt(self):
        prompt = super().next_prompt()
        if prompt is not None and prompt["stage"] == "stage2":
            prompt["examples"] = self.record["examples"]
            prompt["max_reason_words"] = self.record.get("max_reason_words")
        return prompt


def load_states(root, records, rounds, manifest):
    saved = load_groups(root, manifest, records, [GROUP])[GROUP]
    return {r["idx"]: ReflectionState(r, rounds, saved[r["idx"]]) for r in records}
