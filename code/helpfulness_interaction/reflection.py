"""Helpfulness reflection prompts and minimal stage-level checkpoints."""

import json

from common.io_utils import read_jsonl, redact_secrets
from common.reflection_checkpoints import replay_stages
from common.reflection_state import STAGES, ThreeStageReflection, reflection_material
from helpfulness_inference.core import parse_stage2
from trf_interaction.AskQwen_interaction import run_reflection_step as run_step
from trf_interaction.sources import indexed, require

GROUP = "self_reflection_all"


def build_reflection_prefix(record):
    blocks = []
    for example in record["examples"]:
        blocks.append(
            f"Example {example['example_id']}:{chr(10)}"
            f"Sentence: {json.dumps(example['sentence'], ensure_ascii=False)}{chr(10)}"
            f"Pseudo-label: {json.dumps(example['skills'], ensure_ascii=False)}"
        )
    examples = chr(10).join(blocks) or "No examples are available."
    return (
        "Self-reflection. Update your judgments from the latest structured results in the "
        "workspace; do not review a full preceding conversation. Skill is the only label. "
        "The example answers are model pseudo-labels and may be wrong."
        + chr(10) + examples + chr(10)
        + f"Target sentence: {json.dumps(record['sentence'], ensure_ascii=False)}"
    )


def freeze_prompts(record, rounds):
    record["reflection_prefix"] = build_reflection_prefix(record)
    record["reflection_prompts"] = []
    if not record["eligible"] or not rounds:
        return
    count = len(record["examples"])
    rating_format = (
        f"Return only JSON with exactly helpfulness. Rate example IDs 1 through {count} "
        "exactly once, with items containing exactly example_id (integer), score "
        '(integer 1 to 5), and reason (one short sentence), e.g. '
        '{"helpfulness":[{"example_id":1,"score":4,"reason":"Relevant skill usage."}]}. '
        "No explanation outside reason.\n"
        if count else 'Return only JSON: {"helpfulness":[]}. No explanation.\n'
    )
    for number in range(1, rounds + 1):
        heading = f"Self-reflection round {number}.\n"
        record["reflection_prompts"].append({
            "stage1": heading +
                "Reassess possible Skill terms in the target; check for omissions and "
                "non-skill text previously included.\n"
                "Return only JSON with exactly has_skill (boolean) and skills (string array). "
                "has_skill must equal whether skills is nonempty; no skills: "
                '{"has_skill":false,"skills":[]}. No explanation.\n',
            "stage2": heading +
                "Using this round's Stage 1 assessment, reassess how helpful each example is "
                "for extracting Skill spans from the target. Reconsider earlier scores and reasons.\n"
                + rating_format,
            "stage3": heading +
                "Using this round's Stage 1 assessment and the helpfulness scores in the workspace, "
                "recheck missing skills, incorrect labels and span boundaries. "
                "Use helpfulness as guidance without a hard score cutoff.\n"
                "Return only JSON with exactly annotated_sentence (string). Copy "
                "the entire target and only insert <skill>...</skill> around Skill spans. "
                "Tags must be balanced, nonempty, nonnested and nonoverlapping. Preserve "
                "every character, including spaces, punctuation and case; removing tags "
                "must reproduce the target exactly. If no Skill, return the full untagged "
                "sentence. No explanation.\n",
        })


def template_material(records, rounds):
    tasks = []
    for record in records:
        if rounds and record["eligible"]:
            current = dict(record)
            freeze_prompts(current, rounds)
            tasks.append((current["reflection_prefix"], current["reflection_prompts"]))
    return reflection_material(tasks)


def run_reflection_step(client, prompt, generation, *, secrets=None):
    # The TRF step already handles requests, raw text and the common Stage 3 parser.
    result = run_step(client, prompt, generation, secrets=secrets)
    if result["status"] == "complete" and prompt["stage"] == "stage2":
        try:
            result["workspace_payload"] = parse_stage2(result["content"], prompt["examples"])
            result["stage3_prompt"] = prompt["stage3_template"]
        except (ValueError, TypeError, KeyError) as error:
            return {"status": "format_error", "error": {
                "stage": "stage2", "type": type(error).__name__,
                "message": redact_secrets(str(error), secrets or []),
            }}
    return result


class ReflectionState(ThreeStageReflection):
    def __init__(self, record, rounds, checkpoint=None):
        require(isinstance(record.get("examples"), list), "Missing frozen Helpfulness examples")

        def read_stage2(content):
            try:
                return parse_stage2(content, record["examples"])
            except (ValueError, TypeError, KeyError):
                return None

        super().__init__(record, rounds, checkpoint,
                         scheduled="pending" if record["eligible"] else "skipped_source_invalid",
                         baseline=record["baseline_prediction"], history_key="history", read_stage2=read_stage2)

    def next_prompt(self):
        prompt = super().next_prompt()
        if prompt is not None and prompt["stage"] == "stage2":
            prompt["examples"] = self.record["examples"]
        return prompt


def load_states(root, records, rounds, manifest):
    path = root / GROUP / "checkpoints.jsonl"
    require(path.is_file(), "Missing reflection checkpoints")
    saved = indexed(read_jsonl(path), "reflection checkpoints")
    require(saved.keys() == indexed(records, "frozen reflection queries").keys() and bool(saved),
            "Reflection checkpoint queries differ from frozen inputs")
    replay_stages(root, manifest, {GROUP: saved})
    return {r["idx"]: ReflectionState(r, rounds, saved[r["idx"]]) for r in records}
