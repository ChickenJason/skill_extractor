"""Shared Skill-span guidance and first-stage prompt builders."""

from __future__ import annotations

import json

from common.prompt_templates import render_template


NO_EXAMPLES = render_template(__file__, "no_examples")
TRF_ROLES = render_template(__file__, "trf_roles")
TRF_EXAMPLE_GUIDANCE = render_template(__file__, "trf_example_guidance", trf_roles=TRF_ROLES)
TRF_STAGE2_SELECTION = render_template(__file__, "trf_stage2_selection")
TRF_REVIEW_GUIDANCE = render_template(__file__, "trf_review_guidance")
TRF_STAGE3_BOUNDARY_GUIDANCE = render_template(
    __file__, "trf_stage3_boundary_guidance", review_guidance=TRF_REVIEW_GUIDANCE,
) + "\n"


def build_skill_terms_stage1_prompt(sentence: str) -> str:
    return render_template(__file__, "stage1", sentence_json=json.dumps(sentence, ensure_ascii=False))


def build_reflection_stage1_prompt(round_number: int) -> str:
    return render_template(__file__, "reflection_stage1", round_number=round_number) + "\n"
