"""Helpfulness ratings and final Skill-span extraction with a shared initial assessment."""

from common.inference_conversation import run_stages
from common.skill_spans import parse_response_with_reconstruction
from helpfulness_inference.core import parse_stage2, validate_reason_limit


def run_conversation(client, prompt_record, generation, **kwargs):
    validate_reason_limit(prompt_record)
    return run_stages(client, prompt_record, generation, ratings=parse_stage2,
                      parse_final=parse_response_with_reconstruction, **kwargs)
