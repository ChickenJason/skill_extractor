"""Shared Skill-span guidance for inference and reflection."""

from __future__ import annotations

import json

from common.initial_assessment import parse_stage1
from common.prompt_templates import render_template


NO_EXAMPLES = render_template(__file__, "no_examples")
REFLECTION_STAGE3_OUTPUT = render_template(__file__, "reflection_stage3_output")
TRF_ROLES = render_template(__file__, "trf_roles")
TRF_EXAMPLE_GUIDANCE = render_template(__file__, "trf_example_guidance", trf_roles=TRF_ROLES)
TRF_STAGE2_SELECTION = render_template(__file__, "trf_stage2_selection")
TRF_REVIEW_GUIDANCE = render_template(__file__, "trf_review_guidance")
TRF_STAGE3_BOUNDARY_GUIDANCE = render_template(
    __file__, "trf_stage3_boundary_guidance", review_guidance=TRF_REVIEW_GUIDANCE,
) + "\n"


def reflection_context(record: dict) -> str:
    annotation = parse_stage1(record["initial_annotation"])
    return render_template(__file__, "reflection_context",
                           annotation_json=json.dumps(annotation, ensure_ascii=False))
