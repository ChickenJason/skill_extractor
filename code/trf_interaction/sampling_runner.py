"""Independent TRF samples with current checkpoints and prediction-only aggregation."""

from copy import deepcopy

from common.qwen_runtime import require_credentials
from common.run_contract import baseline_prompts
from trf_inference.AskQwen_trf import STAGES, run_conversation
from trf_inference.core import template_material
from trf_interaction.sampling import SamplingBranch, run as run_sampling
from trf_interaction.sources import indexed, required_jsonl, require
from trf_interaction.voting import vote_samples

SAMPLING_VERSION = "skill-trf-multi-sample-v2-stage3-boundaries"
SAMPLING_LABEL = "TRF"


def validate_records(records):
    by_id = indexed(records, "sampling inputs")
    require(bool(by_id), "Empty sampling inputs")
    for record in records:
        require(isinstance(record["sentence"], str) and record["sentence"].strip(), "Missing target sentence")
        require(all(isinstance(record["prompts"].get(s), str) and record["prompts"][s].strip() for s in STAGES),
                "Missing original three-stage prompts")
    return sorted(records, key=lambda r: r["idx"])


def source_inputs(source, limit, manifest):
    predictions = required_jsonl(source, "predictions.jsonl")
    statuses = required_jsonl(source, "statuses.jsonl")
    prompts = indexed(baseline_prompts(source, manifest, template_material()), "TRF prompts")
    records = []
    for idx in sorted(predictions)[:limit]:
        query, saved = predictions[idx], prompts[idx]
        require(saved["sentence"] == query["sentence"], f"TRF prompt sentence differs idx={idx}")
        records.append({"idx": idx, "sentence": query["sentence"], "prompts": deepcopy(saved["prompts"]),
                        "baseline_status": statuses[idx]["status"], "baseline_prediction": query["prediction"]})
    return validate_records(records)


def run(args, **kwargs):
    branch = SamplingBranch(
        "trf", SAMPLING_LABEL, SAMPLING_VERSION, template_material,
        source_inputs, validate_records, run_conversation, require_credentials, vote_samples,
    )
    return run_sampling(branch, args, **kwargs)
