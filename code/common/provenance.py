"""Source stamps shared by annotation consumers and frozen inference inputs."""

from common.consensus import check_consensus
from common.consensus.config import consensus_scope
from common.io_utils import require, sha256_file, sha256_json
from common.run_contract import STAGES, annotation_settings, check_fields, valid_digest

SPAN_RULES = ("span_f1", "span_jaccard")


def ranking_metadata(rule: str) -> dict[str, str]:
    """Each scoring rule has exactly one supported ordering."""
    if rule == "exact_votes":
        return {"tie_break": "score_desc, similarity_desc, idx_asc"}
    if rule in SPAN_RULES:
        return {"tie_break": "score_desc, valid_votes_desc, similarity_desc, idx_asc"}
    raise ValueError(f"Unknown ranking rule: {rule}")


def validate_retrieval(value):
    """Validate and return just the ranking fields shared across the two branches."""
    require(isinstance(value, dict) and all(type(value.get(k)) is int and value[k] > 0
                                           for k in ("neighbors", "examples")), "Invalid retrieval counts")
    metadata = ranking_metadata(value.get("ranking_rule"))
    require(value.keys() <= {"neighbors", "examples", "ranking_rule", "tie_break", "trf_top_k", "source"}
            and value.get("tie_break") == metadata["tie_break"], "Invalid or unsupported retrieval parameters")
    return {key: value[key] for key in ("neighbors", "examples", "ranking_rule", *metadata)}


@consensus_scope()
def annotation_origin(manifest):
    settings = annotation_settings(manifest)
    origin = {key: settings[key] for key in (
        "dataset_id", "input_sha256", "selected_count", "selected_indexes_sha256",
        "selected_sentences_sha256", "aggregation", "aggregation_sha256")}
    origin.update({key: manifest[key] for key in ("run_id", "decisions_sha256", "audit_sha256")})
    check_origin(origin)
    return origin


def check_origin(origin):
    fields = {"dataset_id", "input_sha256", "selected_count", "selected_indexes_sha256",
              "selected_sentences_sha256", "run_id", "decisions_sha256", "audit_sha256"}
    require(isinstance(origin, dict) and set(origin) == fields | {"aggregation", "aggregation_sha256"}
            and origin.get("run_id") and origin.get("dataset_id")
            and type(origin.get("selected_count")) is int and origin["selected_count"] >= 0
            and all(valid_digest(origin.get(key)) for key in (
                "input_sha256", "selected_indexes_sha256", "selected_sentences_sha256",
                "decisions_sha256", "audit_sha256")), "Missing self-annotation source identity")
    check_consensus(origin, allowed_fields=fields)


def check_dataset(origin, path, records):
    from common.io_utils import load_json
    require(origin["input_sha256"] == sha256_file(path)
            and origin["selected_indexes_sha256"] == sha256_json([r["idx"] for r in load_json(path)])
            and origin["selected_sentences_sha256"] == sha256_json(sorted(
                (r["idx"], r["sentence"]) for r in records)), "Example dataset or selected rows differ")


@consensus_scope()
def check_upstream(settings, branch):
    """Validate the evidence shared by baseline runs and sampling."""
    require(branch in ("trf", "helpfulness"), "Unknown inference branch")
    require(type(settings.get("stage1_max_tokens")) is int and settings["stage1_max_tokens"] > 0,
            "Invalid stage1_max_tokens. Rebuild the baseline.")
    upstream = settings.get("upstream")
    fields = {"annotation", "query_annotation"}
    if branch == "trf":
        fields.add("trf")
    check_fields(upstream, fields, "self-annotation source", optional={"snapshot"})
    if "snapshot" in upstream:
        require(valid_digest(upstream["snapshot"]), "Invalid retrieval snapshot identity")
    check_origin(upstream["annotation"])
    check_origin(upstream["query_annotation"])
    if branch == "trf":
        trf = upstream["trf"]
        digests = {"trf_sha256", "vectors_sha256", "metadata_sha256"}
        check_fields(trf, digests | {"annotation"}, "TRF inputs")
        require(all(valid_digest(trf[key]) for key in digests), "Missing TRF inputs")
        check_origin(trf["annotation"])


def check_inference_source(settings, branch):
    from common.qwen_runtime import validate_settings

    check_fields(settings, {"config_path", "model", "generation", "stage1_max_tokens", "limit",
                            "upstream", "inputs", "retrieval"}, "inference settings")
    validate_settings(settings)
    check_upstream(settings, branch)
    retrieval = validate_retrieval(settings["retrieval"])
    extra = "trf_top_k" if branch == "trf" else "source"
    check_fields(settings["retrieval"], {*retrieval, extra}, "inference retrieval")
    paths = {"query_input"}
    if "snapshot" in settings["upstream"]:
        paths.update({"retrieval_input", "snapshot_decisions"})
    else:
        paths.update({"demo_input", "decisions", "demo_embeddings", "query_embeddings"})
        if retrieval["ranking_rule"] in SPAN_RULES:
            paths.add("uncertainty_audit")
    if branch == "trf":
        paths.update({"trf_input", "trf_embeddings"})
    check_fields(settings["inputs"], paths, "inference inputs", optional={"query_decisions"})
    for entry in settings["inputs"].values():
        check_fields(entry, {"path"}, "inference input path")
        require(isinstance(entry["path"], str) and entry["path"].strip(), "Invalid inference input path")


def validate_prompt(record, branch):
    prompts = record.get("prompts")
    require(isinstance(prompts, dict) and set(prompts) == set(STAGES) and
            all(isinstance(p, str) and p.strip() for p in prompts.values()),
            f"Invalid {branch} three-stage prompt snapshot")
    if branch == "helpfulness":
        from helpfulness_inference.core import validate_frozen_task
        validate_frozen_task(record)
