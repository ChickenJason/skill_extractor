"""Helpfulness reflection prompts and minimal stage-level checkpoints."""

from copy import deepcopy
import json

from common.io_utils import atomic_write_jsonl, read_jsonl, redact_secrets
from helpfulness_inference.core import parse_stage2
from trf_interaction.AskQwen_interaction import run_reflection_step as run_step
from trf_interaction.sources import indexed, require

GROUP = "self_reflection_all"
STAGES = ("stage1", "stage2", "stage3")


def render_examples(examples, ratings=None):
    scores = {r["example_id"]: r for r in ratings["helpfulness"]} if ratings is not None else None
    blocks = []
    for example in examples:
        number = example["example_id"]
        rating = scores[number] if scores is not None else None
        heading = f"Example {number}" + (f" (helpfulness={rating['score']})" if rating else "")
        block = (f"{heading}:\nSentence: {json.dumps(example['sentence'], ensure_ascii=False)}\n"
                 f"Pseudo-label: {json.dumps(example['skills'], ensure_ascii=False)}")
        if rating:
            block += f"\nReason: {json.dumps(rating['reason'], ensure_ascii=False)}"
        blocks.append(block)
    return "\n".join(blocks) or "No examples are available."


def freeze_prompts(record, rounds):
    record["reflection_prompts"] = []
    if not record["eligible"] or not rounds:
        return
    examples = render_examples(record["examples"])
    target = f"Target sentence: {json.dumps(record['sentence'], ensure_ascii=False)}"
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
        common = (f"Self-reflection round {number}. Review the preceding conversation; "
                  "retain or revise earlier judgments as warranted.\n")
        record["reflection_prompts"].append({
            "stage1": common +
                "Reassess possible Skill terms in the target; check for omissions and "
                "non-skill text previously included. Skill is the only label.\n"
                "Return only JSON with exactly has_skill (boolean) and skills (string array). "
                "has_skill must equal whether skills is nonempty; no skills: "
                '{"has_skill":false,"skills":[]}. No explanation.\n' + target,
            "stage2": common +
                "Using this round's Stage 1 assessment, reassess how helpful each example is "
                "for extracting Skill spans from the target. Reconsider earlier scores and reasons. "
                "The example answers are model pseudo-labels and may be wrong.\n" +
                examples + "\n" + rating_format + target,
            "stage3": {
                "prefix": common +
                    "Using this round's Stage 1 assessment and the helpfulness scores below, "
                    "recheck missing skills, incorrect labels and span boundaries. Skill is the "
                    "only label. The example answers are model pseudo-labels and may be wrong. "
                    "Use helpfulness as guidance without a hard score cutoff.\n",
                "suffix": "\nReturn only JSON with exactly annotated_sentence (string). Copy "
                    "the entire target and only insert <skill>...</skill> around Skill spans. "
                    "Tags must be balanced, nonempty, nonnested and nonoverlapping. Preserve "
                    "every character, including spaces, punctuation and case; removing tags "
                    "must reproduce the target exactly. If no Skill, return the full untagged "
                    "sentence. No explanation.\n" + target,
            },
        })


def run_reflection_step(client, prompt, generation, *, secrets=None):
    # The TRF step already handles requests, raw text and the common Stage 3 parser.
    result = run_step(client, prompt, generation, secrets=secrets)
    if result["status"] == "complete" and prompt["stage"] == "stage2":
        try:
            ratings = parse_stage2(result["content"], prompt["examples"])
            template = prompt["stage3_template"]
            result["stage3_prompt"] = (template["prefix"] +
                render_examples(prompt["examples"], ratings) + template["suffix"])
        except (ValueError, TypeError, KeyError) as error:
            return {"status": "format_error", "error": {
                "stage": "stage2", "type": type(error).__name__,
                "message": redact_secrets(str(error), secrets or []),
            }}
    return result


class ReflectionState:
    def __init__(self, record, rounds, checkpoint=None):
        self.record, self.rounds = record, rounds
        self.responses, self.stage3_prompts = [], []
        self.status = ("skipped_source_invalid" if not record["eligible"] else
                       "pending" if rounds else "complete")
        self.error = None
        self.prediction = record["baseline_prediction"] if self.status != "pending" else None
        if checkpoint is not None:
            self.responses = checkpoint["responses"]
            self.stage3_prompts = checkpoint["stage3_prompts"]
            require(isinstance(self.responses, list)
                    and all(isinstance(r, str) for r in self.responses)
                    and len(self.responses) <= 3 * rounds, "Invalid reflection checkpoint position")
            require(isinstance(self.stage3_prompts, list)
                    and all(isinstance(p, str) for p in self.stage3_prompts)
                    and len(self.stage3_prompts) == (len(self.responses) + 1) // 3,
                    "Missing saved Stage 3 prompt for completed Stage 2")
            self.status, self.prediction = checkpoint["status"], checkpoint["prediction"]
            error = checkpoint.get("error")
            self.error = ({k: error[k] for k in ("stage", "type", "message") if k in error}
                          if isinstance(error, dict) and self.status.endswith("_error") else None)
            if not record["eligible"]:
                require(self.status == "skipped_source_invalid" and not self.responses,
                        "Checkpoint for skipped query")
            elif len(self.responses) == 3 * rounds:
                require(self.status == "complete" and isinstance(self.prediction, dict),
                        "Incomplete final reflection checkpoint")
            else:
                require(self.status in ("pending", "request_error", "format_error")
                        and self.prediction is None, "Invalid unfinished reflection checkpoint")
        if record["eligible"] and rounds:
            require(len(record["reflection_prompts"]) == rounds, "Missing frozen reflection prompts")
        self.history = deepcopy(record["history"])
        for position, content in enumerate(self.responses):
            self.history.extend([{"role": "user", "content": self._prompt(position)},
                                 {"role": "assistant", "content": content}])

    def _prompt(self, position):
        number, offset = divmod(position, 3)
        return (self.stage3_prompts[number] if offset == 2 else
                self.record["reflection_prompts"][number][STAGES[offset]])

    def next_prompt(self):
        if self.status in ("complete", "skipped_source_invalid"):
            return None
        position = len(self.responses)
        number, offset = divmod(position, 3)
        prompt = {
            "idx": self.record["idx"], "sentence": self.record["sentence"],
            "round": number + 1, "stage": STAGES[offset],
            "messages": self.history + [{"role": "user", "content": self._prompt(position)}],
        }
        if offset == 1:
            prompt["examples"] = self.record["examples"]
            prompt["stage3_template"] = self.record["reflection_prompts"][number]["stage3"]
        return prompt

    def accept(self, result):
        if result["status"] == "complete":
            prompt = self.next_prompt()
            self.history = prompt["messages"] + [{"role": "assistant", "content": result["content"]}]
            self.responses.append(result["content"])
            if prompt["stage"] == "stage2":
                self.stage3_prompts.append(result["stage3_prompt"])
            self.status = "complete" if len(self.responses) == 3 * self.rounds else "pending"
            self.prediction = result["prediction"] if self.status == "complete" else None
            self.error = None
        else:
            self.status, self.error = result["status"], result.get("error")
            self.prediction = None

    def checkpoint(self):
        return {"idx": self.record["idx"], "responses": self.responses,
                "stage3_prompts": self.stage3_prompts, "status": self.status,
                "error": self.error, "prediction": self.prediction}


def load_states(root, records, rounds):
    path = root / GROUP / "checkpoints.jsonl"
    require(path.is_file(), "Missing reflection checkpoints")
    saved = indexed(read_jsonl(path), "reflection checkpoints")
    require(set(saved) == {r["idx"] for r in records},
            "Reflection checkpoint queries differ from frozen inputs")
    return {r["idx"]: ReflectionState(r, rounds, saved[r["idx"]]) for r in records}


def save_states(root, states):
    # Commit both the Stage 2 response and its next prompt before projecting outputs.
    atomic_write_jsonl(root / GROUP / "checkpoints.jsonl", [s.checkpoint() for s in states.values()])
    atomic_write_jsonl(root / GROUP / "predictions.jsonl", [
        {"idx": s.record["idx"], "sentence": s.record["sentence"], "prediction": s.prediction}
        for s in states.values()])
    atomic_write_jsonl(root / GROUP / "statuses.jsonl", [
        {"idx": s.record["idx"], "status": s.status, "error": s.error}
        for s in states.values()])


def has_errors(states):
    return any(s.status in ("pending", "request_error", "format_error") for s in states.values())
