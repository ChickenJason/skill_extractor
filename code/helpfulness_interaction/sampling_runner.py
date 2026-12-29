"""Sample fresh Helpfulness conversations and persist compact sample checkpoints."""

from common.io_utils import require
from common.qwen_runtime import require_credentials
from helpfulness_inference.AskQwen_helpfulness import run_conversation
from helpfulness_interaction.sources import source_inputs, validate_records
from common.sampling import SamplingBranch, run as run_sampling

SAMPLING_LABEL = "Helpfulness"
REAGGREGATION_FORBIDDEN = (
    "helpfulness_run", "scope", "limit", "model", "max_tokens",
    "samples", "temperature", "reflection_rounds", "reflection_workspace", "workers",
)


def run(args, **kwargs):
    require(args.reflection_workspace is None, "--reflection-workspace requires --variant self_reflection")
    branch = SamplingBranch(
        "helpfulness", SAMPLING_LABEL,
        source_inputs, validate_records, run_conversation, require_credentials,
    )
    return run_sampling(branch, args, **kwargs)
