"""TRF evidence and final Skill-span extraction with a shared initial assessment."""

from common.inference_conversation import run_stages
from common.skill_spans import parse_response_with_reconstruction


def run_conversation(client, prompt_record, generation, **kwargs):
    return run_stages(client, prompt_record, generation,
                      parse_final=parse_response_with_reconstruction, **kwargs)
