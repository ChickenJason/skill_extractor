"""Independent TRF samples with current checkpoints and prediction-only aggregation."""

from common.io_utils import require
from common.qwen_runtime import require_credentials
from common.sampling_lifecycle import sampling_inputs, validate_inputs
from trf_inference.AskQwen_trf import run_conversation
from common.sampling import SamplingBranch, run as run_sampling

SAMPLING_LABEL = "TRF"


def validate_records(records):
    records = validate_inputs(records, "trf")
    for record in records:
        evidence = record.get("retrieval")
        require(isinstance(evidence, dict) and isinstance(evidence.get("demonstrations"), list),
                f"Missing TRF examples idx={record['idx']}")
        for demo in evidence["demonstrations"]:
            require(isinstance(demo, dict) and isinstance(demo.get("sentence"), str)
                    and demo["sentence"].strip() and isinstance(demo.get("trfs"), list) and all(
                        isinstance(t, dict) and isinstance(t.get("word"), str) and t["word"].strip()
                        for t in demo["trfs"]),
                    f"Invalid TRF example idx={record['idx']}")
    return records


def source_inputs(source, limit, manifest):
    records = validate_records([record for record, _ in sampling_inputs(source, manifest)])[:limit]
    for record in records:
        record["retrieval"] = {"demonstrations": [
            {"sentence": demo["sentence"], "trfs": [{"word": t["word"]} for t in demo["trfs"]]}
            for demo in record["retrieval"]["demonstrations"]]}
    return records


def run(args, **kwargs):
    branch = SamplingBranch(
        "trf", SAMPLING_LABEL,
        source_inputs, validate_records, run_conversation, require_credentials,
    )
    return run_sampling(branch, args, **kwargs)
