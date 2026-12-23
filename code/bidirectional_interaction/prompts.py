"""Render a private three-stage prefix, the last pair of answers and a fixed review task."""

from copy import deepcopy
import json

from common.prompt_templates import render_template
from common.skill_prompts import TRF_REVIEW_GUIDANCE, TRF_ROLES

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
        render_template(__file__, "origin_baseline") if source == 0
        else render_template(__file__, "origin_round", source=source)
    )
    return render_template(
        __file__, "workspace", round_number=round_number, total_rounds=total_rounds,
        source=source, origin=origin, branch=BRANCH_NAMES[branch], answer=answers[branch],
        peer=BRANCH_NAMES[peer], peer_answer=answers[peer],
    )


def build_workspaces(sentence, round_number, total_rounds, source):
    """Serialize each prediction once for the two views of a synchronous round."""
    answers = {
        b: json.dumps(prediction_payload(sentence, source[b]["prediction"]), ensure_ascii=False)
        for b in BRANCHES
    }
    return {b: build_workspace(b, round_number, total_rounds, answers) for b in BRANCHES}


def build_task(branch, sentence):
    trf_review = ""
    if branch == "trf":
        trf_review = render_template(
            __file__, "trf_review", trf_roles=TRF_ROLES, review_guidance=TRF_REVIEW_GUIDANCE,
        ) + "\n\n"
    return render_template(
        __file__, "task", branch=BRANCH_NAMES[branch], trf_review=trf_review,
        sentence_json=json.dumps(sentence, ensure_ascii=False),
    )


def render_messages(prefix, workspace, task):
    return [
        *deepcopy(prefix),
        {"role": "user", "content": workspace},
        {"role": "user", "content": task},
    ]
