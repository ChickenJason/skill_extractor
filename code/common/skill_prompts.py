"""Prompt text shared by Skill-span inference branches."""

from __future__ import annotations

import json


TRF_STAGE3_BOUNDARY_GUIDANCE = (
    "TRFs can also provide cues to peripheral wording, such as expressions of experience, "
    "proficiency, and job requirements. Use these cues together with the sentence context "
    "to distinguish peripheral wording from the skill concept itself. Retain words needed "
    "to specify the skill's object, domain, tool, or method; exclude wording that only "
    "describes experience, degree of proficiency, or requirements. "
    "For example, in experience in project planning, mark project planning. "
    "TRFs are auxiliary cues, not verified skill boundaries.\n"
)


def ensure_trf_stage3_boundary_guidance(prompt: str) -> str:
    """Add guidance once when preparing new prompts, never when resuming a run."""
    if TRF_STAGE3_BOUNDARY_GUIDANCE.rstrip() in prompt:
        return prompt
    return TRF_STAGE3_BOUNDARY_GUIDANCE + prompt


def build_skill_terms_stage1_prompt(sentence: str) -> str:
    """Return the original TRF preliminary Skill-term prompt unchanged."""
    target = json.dumps(sentence, ensure_ascii=False)
    return (
        "Task: identify possible Skill terms in the target sentence. Skill is the only label. "
        "List each possible skill term, or represent None with has_skill=false and skills=[]. "
        "Return only a JSON object with boolean has_skill and string-list skills. "
        "If has_skill=true, skills must be nonempty.\n"
        f"Target sentence: {target}"
    )
