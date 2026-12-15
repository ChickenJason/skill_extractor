"""Sample fresh Helpfulness conversations and persist compact sample checkpoints."""

from common.qwen_runtime import require_credentials
from helpfulness_inference.AskQwen_helpfulness import run_conversation
from helpfulness_inference.core import template_material
from helpfulness_interaction.sources import source_inputs, validate_records
from trf_interaction.sampling import SamplingBranch, run as run_sampling
from trf_interaction.voting import vote_samples

SAMPLING_VERSION = "skill-helpfulness-multi-sample-v1"
SAMPLING_LABEL = "Helpfulness"
REAGGREGATION_FORBIDDEN = (
    "helpfulness_run", "scope", "limit", "model", "max_tokens",
    "samples", "temperature", "iou_threshold", "reflection_rounds", "workers",
)


def run(args, **kwargs):
    branch = SamplingBranch(
        "helpfulness", SAMPLING_LABEL, SAMPLING_VERSION, template_material,
        source_inputs, validate_records, run_conversation, require_credentials, vote_samples,
    )
    return run_sampling(branch, args, **kwargs)
