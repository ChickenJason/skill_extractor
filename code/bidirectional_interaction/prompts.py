"""Render a private three-stage prefix, the last pair of answers and a fixed review task."""

from copy import deepcopy
import json

BRANCHES = ("trf", "helpfulness")
STAGES = ("stage1", "stage2", "stage3")
BRANCH_NAMES = {"trf": "TRF", "helpfulness": "Helpfulness"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_prediction(sentence, prediction):
    require(isinstance(prediction, dict) and type(prediction.get("has_skill")) is bool,
            "Prediction must have boolean has_skill")
    spans = prediction.get("spans")
    require(isinstance(spans, list) and prediction["has_skill"] == bool(spans),
            "Prediction has_skill/spans mismatch")
    cleaned = []
    for span in spans:
        require(isinstance(span, dict), "Invalid span")
        start, end = span.get("start"), span.get("end")
        require(type(start) is int and type(end) is int and 0 <= start < end <= len(sentence),
                "Invalid span offsets")
        require(span.get("text") == sentence[start:end] and bool(span["text"].strip()),
                "Span text differs from the original sentence")
        cleaned.append({"start": start, "end": end, "text": span["text"]})
    cleaned.sort(key=lambda s: (s["start"], s["end"]))
    require(all(a["end"] <= b["start"] for a, b in zip(cleaned, cleaned[1:])),
            "Overlapping spans")
    return {"has_skill": bool(cleaned), "spans": cleaned}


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
    """Cover both workspace layouts only when those rounds can run."""
    answers = {b: f"<{b} prediction>" for b in BRANCHES}
    return [render_messages([], build_workspace(branch, n, rounds, answers),
                            build_task(branch, "<target>"))
            for n in range(1, min(2, rounds) + 1) for branch in BRANCHES]
