"""One on-disk run format. Check identity before reading or repairing checkpoints."""

from pathlib import Path
import re

from common.io_utils import atomic_write_jsonl, load_json, required_jsonl, sha256_json, validate_run_id

RUN_SCHEMA = 6
STAGES = ("stage1", "stage2", "stage3")
VOTING_VERSION = "skill-span-consensus-fallback-v6-iou"
REFLECTION_CHECKPOINT = 2


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def require_run_header(manifest, mode, branch=None):
    """Validate the run format, branch and provider independently of stored digests."""
    from common.skill_spans import PARSER_VERSION

    if (not isinstance(manifest, dict) or manifest.get("mode") != mode
            or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != RUN_SCHEMA):
        raise ValueError(f"Incompatible {mode} run. Use a new run-id.")
    if manifest.get("branch") != branch:
        raise ValueError(f"Wrong branch for {branch or mode}. Use a new run-id.")
    if manifest.get("status") == "preview":
        raise ValueError("Preview runs cannot resume or supply results. Use a new run-id.")
    if not isinstance(manifest.get("run_id"), str):
        raise ValueError("Missing run ID. Use a new run-id.")
    validate_run_id(manifest["run_id"])
    settings = manifest.get("settings")
    if not isinstance(settings, dict) or "compatibility" in manifest:
        raise ValueError(f"Incompatible {mode} settings. Use a new run-id.")

    # Only structural identifiers used by this mode belong in a run header.
    expected = {}
    if mode != "self_annotation":
        expected["parser_version"] = PARSER_VERSION
    if mode == "multi_sample":
        expected["voting_version"] = VOTING_VERSION
    if (mode == "self_reflection" and branch == "trf") or (
        mode == "trf_interaction" and settings.get("variant") == "all"
    ):
        expected["reflection_version"] = REFLECTION_CHECKPOINT
    if any(type(manifest.get(k)) is not type(v) or manifest[k] != v for k, v in expected.items()):
        raise ValueError(f"Incompatible {mode} run. Use a new run-id.")
    for block, allowed in ((manifest, {"schema_version", *expected}), (settings, set())):
        if any(name.endswith("version") and name not in allowed for name in block):
            raise ValueError("Incompatible run metadata. Use a new run-id.")
    provider = manifest.get("provider")
    if ("model" in manifest or not isinstance(provider, dict)
            or provider.keys() - {"name", "resolved", "api_key", "base_url"}
            or provider.get("resolved") not in ("qwen", "openai")):
        raise ValueError("Missing or invalid resolved provider. Use a new run-id.")
    return manifest


def require_run(manifest, mode, branch=None):
    require_run_header(manifest, mode, branch)
    # A run may not have published anything yet. Reject damaged catalogues
    # before even repairing a torn log, compacting a snapshot or calling a model.
    hashes = manifest.get("results_sha256", {})
    if not isinstance(hashes, dict) or any(
        not name.endswith(".jsonl") or not valid_digest(value) for name, value in hashes.items()
    ):
        raise ValueError("Invalid results_sha256 in run manifest")
    if mode == "inference":
        check_identity(manifest)
    return manifest


def checkpoint_identity(manifest, *, settings_override=None):
    """Only immutable, result-affecting fields belong to a run's checkpoint identity."""
    # Retain legacy header fields in the identity of already committed checkpoints.
    keys = ("schema_version", "run_id", "mode", "branch", "settings", "sources", "sources_config",
            "input_sha256", "template_sha256", "prompts_sha256", "groups", "retrieval",
            "offline_reaggregation", "reaggregation_source",
            "parser_version", "voting_version", "reflection_version")
    payload = {k: manifest[k] for k in keys if k in manifest}
    if settings_override is not None:
        payload["settings"] = settings_override
    payload["provider"] = manifest["provider"]["resolved"]
    return sha256_json(payload)


def check_identity(manifest):
    if manifest.get("config_sha256") != checkpoint_identity(manifest):
        raise ValueError("Frozen configuration changed. Use a new run-id.")
    return manifest["config_sha256"]


def track_progress(manifest, group, positions, *, restoring=False):
    """A replayed log may advance the last publication, but cannot undo it."""
    current = positions if isinstance(positions, list) else list(positions)
    if restoring:
        progress = manifest.get("checkpoint_progress")
        saved = progress.get(group) if isinstance(progress, dict) else None
        if (not isinstance(saved, list) or len(saved) != len(current)
                or any(type(old) is not int or not 0 <= old <= new for old, new in zip(saved, current))):
            raise ValueError(f"Missing or regressed checkpoint progress for {group}. Use a new run-id.")
    manifest.setdefault("checkpoint_progress", {})[group] = current


def track_attempts(manifest, group, records, attempts, latest, *, restoring=False):
    # Permanent logs retain every retry. Completed queries must never be scheduled again.
    completed = (int(latest.get(r["idx"], {}).get("status") == "complete") for r in records)
    track_progress(manifest, group, [len(attempts), *completed], restoring=restoring)


def bind_checkpoint(row, identity, group=""):
    """Bind each durable row to its run and group, including during interrupted compaction."""
    return {**row, "checkpoint_sha256": sha256_json([identity, group, row])}


def checked_checkpoint(row, identity, group=""):
    digest = row.pop("checkpoint_sha256", None)
    if digest != sha256_json([identity, group, row]):
        where = f"idx={row.get('idx')}"
        if isinstance(row.get("rounds"), list):
            where += f" round={len(row['rounds'])}"
        raise ValueError(f"Invalid checkpoint identity or content {where}. Use a new run-id.")
    return row


def publish_result(root, manifest, name, rows):
    """Publish data with a digest. Prompt exports are for inspection and reuse."""
    if not isinstance(rows, list):
        rows = list(rows)
    atomic_write_jsonl(root / name, rows)
    hashes = manifest.setdefault("results_sha256", {})
    if Path(name).name == "prompts.jsonl":
        hashes.pop(name, None)
    else:
        hashes[name] = sha256_json(rows)


def published_result(root, manifest, name):
    """Verify only a consumed file, using the same parsed records that go downstream."""
    rows = required_jsonl(root, name)
    hashes = manifest.get("results_sha256")
    if not isinstance(hashes, dict) or hashes.get(name) != sha256_json(list(rows.values())):
        raise ValueError(f"Published result differs from {root}: {name}. Republish the source run.")
    return rows


def read_baseline(root: Path, branch: str):
    return require_run(load_json(root / "manifest.json"), "inference", branch)


def inference_inputs(records):
    """Keep the query, retrieved evidence and example mapping separate from prompt text."""
    return [{key: value for key, value in row.items() if key != "prompts"} for row in records]


def interaction_input_digest(records):
    """Bind saved examples, predictions and replies without including prompt wording."""
    inputs = []
    for record in records:
        data = {key: value for key, value in record.items()
                if key not in ("prompts", "reflection_prefix", "reflection_prompts")}
        if "trf" in data:
            data["trf"] = {key: value for key, value in data["trf"].items() if key != "prompts"}
        for key in ("history", "trf_history"):
            if key in data:
                data[key] = [msg for msg in data[key] if msg["role"] == "assistant"]
        inputs.append(data)
    return sha256_json(inputs)


def check_interaction_inputs(manifest, records):
    # Older logs remain bound to their original config_sha256 and have no input-only digest.
    if "input_sha256" in manifest and manifest["input_sha256"] != interaction_input_digest(records):
        raise ValueError("Frozen input data changed. Use a new run-id.")


def baseline_prompts(root: Path, manifest):
    path = root / "prompts" / "records.json"
    if not path.is_file():
        raise ValueError(f"Missing baseline prompt snapshot: {path}")
    records = load_json(path)
    if "input_sha256" in manifest and manifest["input_sha256"] != sha256_json(inference_inputs(records)):
        raise ValueError("Baseline queries or retrieval evidence changed. Use a new run-id.")
    return records
