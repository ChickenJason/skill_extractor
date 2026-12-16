"""Check identity at the boundary between sampling, replay and publication."""

from common.run_contract import require_run
from common.io_utils import atomic_write_json, indexed, jsonl_sha256, load_json, read_jsonl, sha256_file


def frozen_records(root, manifest):
    path = root / "prompts/records.json"
    if not path.is_file() or sha256_file(path) != manifest["prompts_sha256"]:
        raise ValueError("Missing or changed self-annotation prompts. Use a new run-id.")
    return load_json(path)[:manifest["compatibility"]["limit"]]


def load_latest_query_records(path, manifest, prompts):
    """Validate every attempt before selecting the last attempt for each sentence."""
    expected = indexed(prompts, "Frozen self-annotation prompts")
    config = manifest["compatibility"]
    if len(expected) != config["selected_count"]:
        raise ValueError("Inconsistent frozen sentence count")
    latest = {}
    for row in read_jsonl(path):
        idx = row.get("idx")
        if (type(idx) is not int or idx not in expected
                or set(row) != {"run_id", "idx", "sentence", "prompt", "model", "status", "samples", "created_at"}
                or row["run_id"] != manifest["run_id"] or row["model"] != config["model"]["name"]
                or row["sentence"] != expected[idx]["sentence"] or row["prompt"] != expected[idx]["prompt"]):
            raise ValueError(f"Raw answer does not match this run and prompt at idx={idx}")
        samples = row["samples"]
        if (not isinstance(samples, list) or len(samples) != 5
                or any(not isinstance(s, dict) or type(s.get("sample_index")) is not int
                       or s.get("status") not in ("ok", "failed") for s in samples)
                or {s["sample_index"] for s in samples} != set(range(5))):
            raise ValueError(f"Invalid five-sample answer at idx={idx}")
        count = sum(s["status"] == "ok" for s in samples)
        if row["status"] != ("complete" if count == 5 else "partial_failed" if count else "failed"):
            raise ValueError(f"Inconsistent raw answer status at idx={idx}")
        latest[idx] = row
    return latest


def annotation_source(path, audit=None):
    manifest = require_run(load_json(path.parent.parent / "manifest.json"), "self_annotation")
    if manifest.get("status") not in ("completed", "completed_with_errors"):
        raise ValueError("Expected completed self-annotation decisions")
    return manifest, checked_decisions(path, manifest, audit)


def check_artifact(path, digest):
    if not path.is_file() or sha256_file(path) != digest:
        raise ValueError(f"File differs from the published run: {path.name}")


ARTIFACTS = {
    "parsed_sha256": "parsed/samples.jsonl",
    "consensus_sha256": "aggregated/consensus.jsonl",
    "audit_sha256": "aggregated/uncertainty_audit.jsonl",
    "decisions_sha256": "selected/decisions.jsonl",
    "annotations_sha256": "selected/annotations.json",
}


def published_hashes(paths):
    return {key: sha256_file(paths.root / name) for key, name in ARTIFACTS.items()}


def prepare_republication(paths, manifest, **outputs):
    """Revoke affected publications before replacing an upstream file, even on interruption."""
    hashes = {key: jsonl_sha256(rows) for key, rows in outputs.items()}
    if any(manifest.get(key) != digest for key, digest in hashes.items()):
        for key in ARTIFACTS:
            if key != "parsed_sha256" or key in hashes:
                manifest.pop(key, None)
        manifest.pop("postprocessing", None)
        atomic_write_json(paths.manifest, manifest)
    return hashes


def checked_decisions(path, manifest, audit=None):
    settings = manifest.get("compatibility", {})
    if not path.is_file() or sha256_file(path) != manifest.get("decisions_sha256"):
        raise ValueError("Decisions differ from the published self-annotation run")
    if audit is not None and (not audit.is_file() or sha256_file(audit) != manifest.get("audit_sha256")):
        raise ValueError("Uncertainty audit differs from the published self-annotation run")
    rows = read_jsonl(path)
    if len(indexed(rows, "Selected decisions")) != settings.get("selected_count"):
        raise ValueError("Decision count differs from the run manifest")
    if (not settings.get("dataset_id") or not settings.get("input_sha256")
            or any(not isinstance(r.get("sentence"), str) or r.get("record_id") != str(r["idx"])
                   or r.get("dataset_id") != settings["dataset_id"]
                   or r.get("source_sha256") != settings["input_sha256"] for r in rows)):
        raise ValueError("Selected decisions do not carry the run identity contract")
    return rows
