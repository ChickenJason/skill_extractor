"""Exactly one system message and two user messages per fusion request."""

import json

from common.prompt_templates import render_template
from common.reflection_render import render_reflection_messages
from common.skill_prompts import TRF_ROLES

ROLE = render_template(__file__, "role", trf_roles=TRF_ROLES)
LEGEND = render_template(__file__, "legend")
TASK = render_template(__file__, "task")


def render_messages(record):
    workspace = {
        "sentence": record["sentence"],
        "TRF": record["predictions"]["trf"],
        "Helpfulness": record["predictions"]["helpfulness"],
    }
    payload = json.dumps(workspace, ensure_ascii=False, separators=(",", ":"))
    return render_reflection_messages(ROLE, LEGEND + "\n" + payload, TASK)
