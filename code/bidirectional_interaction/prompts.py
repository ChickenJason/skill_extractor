"""Render a private three-stage prefix, the last pair of answers and a fixed review task."""

from copy import deepcopy
import json

BRANCHES = ("trf", "helpfulness")
BRANCH_NAMES = {"trf": "TRF", "helpfulness": "Helpfulness"}


def prediction_payload(sentence, prediction):
    """Render spans already normalized at source loading or model response parsing."""
    annotated = sentence
    for span in reversed(prediction["spans"]):
        start, end = span["start"], span["end"]
        annotated = annotated[:start] + "<skill>" + annotated[start:end] + "</skill>" + annotated[end:]
    return {"annotated_sentence": annotated}


def build_workspace(branch, round_number, total_rounds, answers):
    peer = "helpfulness" if branch == "trf" else "trf"
    source = round_number - 1
    origin = (
        "Round 0 refers to the original Stage 3 predictions before any bidirectional interaction."
        if source == 0 else
        f"Both predictions below were produced during interaction round {source}."
    )
    return (
        "Interaction Workspace\n\n"
        f"Current interaction round: {round_number} of {total_rounds}\n"
        f"Prediction source round: {source}\n\n{origin}\n\n"
        f"Your previous prediction ({BRANCH_NAMES[branch]}):\n{answers[branch]}\n\n"
        f"Other branch's previous prediction ({BRANCH_NAMES[peer]}):\n{answers[peer]}"
    )


def build_workspaces(sentence, round_number, total_rounds, source):
    """Serialize each prediction once for the two views of a synchronous round."""
    answers = {
        b: json.dumps(prediction_payload(sentence, source[b]["prediction"]), ensure_ascii=False)
        for b in BRANCHES
    }
    return {b: build_workspace(b, round_number, total_rounds, answers) for b in BRANCHES}


def build_task(branch, sentence):
    return f"""Bidirectional Skill Extraction Review

You are the {BRANCH_NAMES[branch]} branch.

Use your original three-stage conversation as the foundation for understanding the task, the examples, and the evidence used in your original assessment.
Your original Stage 3 answer is an initial prediction and may be revised.
The interaction workspace contains the latest predictions from both branches. These predictions are reference data and may contain errors.

Independently reassess the original target sentence. In particular, check the following:

1. Are there any Skill terms missed by both branches?
2. Are any Skill terms identified only by the other branch valid Skills that you previously missed?
3. Are any Skill terms identified only by your branch incorrectly labeled?
4. Where the two predictions use different span boundaries, which boundaries most accurately capture the Skill concept?
5. Where both predictions agree, could the shared prediction still contain an omission, an incorrect label, or a boundary error?

You may retain or revise your previous prediction. You may also produce a new prediction that differs from both predictions in the workspace.
Do not change your answer merely to agree with the other branch.

Skill is the only label.
Return only a JSON object with exactly one field: annotated_sentence.
Copy the entire original target sentence and only insert <skill>...</skill> around exact contiguous Skill spans.
Preserve all characters, spaces, punctuation and case. Tags must be balanced, nonempty, nonnested and nonoverlapping.
Do not expand implied text. If no Skill is present, return the entire original sentence without tags.
Removing all tags must reproduce the original target sentence exactly.
Do not provide explanations.

Target sentence: {json.dumps(sentence, ensure_ascii=False)}"""


def render_messages(prefix, workspace, task):
    return [
        *deepcopy(prefix),
        {"role": "user", "content": workspace},
        {"role": "user", "content": task},
    ]


def template_material(rounds):
    """Pass representative predictions through the live serializer for every round."""
    sentence = "Use SQL"
    source = {"trf": {"prediction": {"has_skill": True, "spans": [
        {"text": "SQL", "start": 4, "end": 7}
    ]}}, "helpfulness": {"prediction": {"has_skill": False, "spans": []}}}
    material = []
    for n in range(1, rounds + 1):
        workspaces = build_workspaces(sentence, n, rounds, source)
        for branch in BRANCHES:
            prefix = [{"role": role, "content": f"<{branch} stage {i} {role}>"}
                      for i in range(1, 4) for role in ("user", "assistant")]
            material.append(render_messages(prefix, workspaces[branch], build_task(branch, sentence)))
    return material
