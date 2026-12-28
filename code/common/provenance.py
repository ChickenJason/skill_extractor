"""Source stamps shared by annotation consumers and frozen inference inputs."""

from common.consensus import check_consensus
from common.io_utils import require, sha256_file, sha256_json
from common.run_contract import STAGES, valid_digest

PROMPT_SCHEMA = {"trf": "trf-three-stage-v1", "helpfulness": "helpfulness-three-stage-v1"}


def annotation_origin(manifest):
    settings = manifest["settings"]
    origin = {key: settings[key] for key in (
        "dataset_id", "input_sha256", "selected_count", "selected_indexes_sha256",
        "selected_sentences_sha256", "consensus_schema", "aggregation", "aggregation_sha256")}
    origin.update({key: manifest[key] for key in ("run_id", "decisions_sha256", "audit_sha256")})
    check_origin(origin)
    return origin


def check_origin(origin):
    require(isinstance(origin, dict) and origin.get("run_id") and origin.get("dataset_id")
            and type(origin.get("selected_count")) is int and origin["selected_count"] >= 0
            and all(valid_digest(origin.get(key)) for key in (
                "input_sha256", "selected_indexes_sha256", "selected_sentences_sha256",
                "decisions_sha256", "audit_sha256")), "Missing self-annotation source identity")
    check_consensus(origin)


def check_dataset(origin, path, records):
    from common.io_utils import load_json
    require(origin["input_sha256"] == sha256_file(path)
            and origin["selected_indexes_sha256"] == sha256_json([r["idx"] for r in load_json(path)])
            and origin["selected_sentences_sha256"] == sha256_json(sorted(
                (r["idx"], r["sentence"]) for r in records)), "Example dataset or selected rows differ")


def check_inference_source(settings, branch):
    require(settings.get("prompt_schema") == PROMPT_SCHEMA[branch],
            f"Incompatible {branch} prompt_schema. Rebuild the baseline.")
    upstream = settings.get("upstream")
    require(isinstance(upstream, dict), "Missing inference source")
    check_origin(upstream.get("annotation"))
    if branch == "trf":
        trf = upstream.get("trf")
        require(isinstance(trf, dict) and valid_digest(trf.get("trf_sha256"))
                and valid_digest(trf.get("vectors_sha256")) and valid_digest(trf.get("metadata_sha256")),
                "Missing TRF inputs")
        check_origin(trf.get("annotation"))


def validate_prompt(record, branch):
    prompts = record.get("prompts")
    require(isinstance(prompts, dict) and set(prompts) == set(STAGES) and
            all(isinstance(p, str) and p.strip() for p in prompts.values()),
            f"Invalid {branch} three-stage prompt snapshot")
    if branch == "helpfulness":
        from helpfulness_inference.core import validate_frozen_task
        validate_frozen_task(record)
