"""Check identity at the boundary between sampling, replay and publication."""

from common.run_contract import track_progress
from common.io_utils import indexed, load_json, read_jsonl, read_recoverable_jsonl, sha256_file


def frozen_records(root, manifest):
    path = root / "prompts/records.json"
    return load_json(path)[:manifest["settings"]["limit"]]


def track_raw_progress(manifest, prompts, raw_count, latest, *, restoring=False):
    completed = (int(latest.get(r["idx"], {}).get("status") == "complete") for r in prompts)
    track_progress(manifest, "self_annotation", [raw_count, *completed], restoring=restoring)


def request_group_status(samples):
    """Classify a sampling attempt for retry, independently of parsing and voting."""
    statuses = {sample["status"] for sample in samples}
    if statuses == {"ok"}:
        return "complete"
    return "partial_failed" if "ok" in statuses else "failed"


def load_latest_query_records(path, manifest, prompts, *, repair_tail=False):
    """Validate every attempt before selecting the last attempt for each sentence."""
    expected = indexed(prompts, "Frozen self-annotation prompts")
    if len(expected) != manifest["settings"]["selected_count"]:
        raise ValueError("Inconsistent frozen sentence count")

    def validate_row(row):
        idx = row.get("idx")
        if row.get("run_id") != manifest["run_id"]:
            raise ValueError(f"Raw answer belongs to a different run at idx={idx}")
        if type(idx) is not int or idx not in expected:
            raise ValueError(f"Raw answer has an unselected idx={idx}")
        if row.get("sentence") != expected[idx]["sentence"]:
            raise ValueError(f"Raw answer sentence differs at idx={idx}")

        samples = row.get("samples")
        if (not isinstance(samples, list) or len(samples) != 5
                or any(not isinstance(s, dict) or type(s.get("sample_index")) is not int
                       or s.get("status") not in ("ok", "failed") for s in samples)
                or {s["sample_index"] for s in samples} != set(range(5))):
            raise ValueError(f"Invalid five-sample answer at idx={idx}")
        if row.get("status") != request_group_status(samples):
            raise ValueError(f"Inconsistent raw answer status at idx={idx}")

    if repair_tail:
        rows, repair = read_recoverable_jsonl(path, validate_row)
    else:
        rows = read_jsonl(path)
        for row in rows:
            validate_row(row)
        repair = None

    latest = {row["idx"]: row for row in rows}
    if repair_tail:
        if "checkpoint_progress" in manifest:
            track_raw_progress(manifest, prompts, len(rows), latest, restoring=True)
        repair()
    return latest, len(rows)


def annotation_source(path):
    """Read completed decisions for retrieval. Publication checks belong to the validator."""
    manifest = load_json(path.parent.parent / "manifest.json")
    if not isinstance(manifest, dict) or manifest.get("status") not in (
        "completed", "completed_with_errors"
    ):
        raise ValueError("Expected completed self-annotation decisions")
    if not path.is_file():
        raise FileNotFoundError(f"Missing self-annotation decisions: {path}")
    return manifest, read_jsonl(path)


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


def checked_decisions(path, manifest, audit=None):
    settings = manifest.get("settings", {})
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
