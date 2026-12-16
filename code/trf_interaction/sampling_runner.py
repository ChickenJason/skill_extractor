"""Independent TRF samples with current checkpoints and prediction-only aggregation."""

from common.io_utils import require
from common.qwen_runtime import require_credentials
from common.sampling_lifecycle import sampling_inputs, validate_inputs
from trf_inference.AskQwen_trf import run_conversation
from trf_inference.core import template_material
from trf_interaction.sampling import SamplingBranch, run as run_sampling
from trf_interaction.voting import vote_samples

SAMPLING_LABEL = "TRF"


def validate_records(records):
    records = validate_inputs(records)
    for record in records:
        for demo in record["retrieval"]["demonstrations"]:
            require(isinstance(demo["sentence"], str) and demo["sentence"].strip()
                    and isinstance(demo["trfs"], list) and all(
                        isinstance(t["word"], str) and t["word"].strip() for t in demo["trfs"]),
                    f"Invalid TRF example idx={record['idx']}")
    return records


def source_inputs(source, limit, manifest):
    records = []
    for record, _, demos in sampling_inputs(source, limit, manifest, template_material):
        record["retrieval"] = {"demonstrations": [
            {"sentence": demo["sentence"], "trfs": [{"word": t["word"]} for t in demo["trfs"]]}
            for demo in demos]}
        records.append(record)
    return validate_records(records)


def run(args, **kwargs):
    branch = SamplingBranch(
        "trf", SAMPLING_LABEL, template_material,
        source_inputs, validate_records, run_conversation, require_credentials, vote_samples,
    )
    return run_sampling(branch, args, **kwargs)
