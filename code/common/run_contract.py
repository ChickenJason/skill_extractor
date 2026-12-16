"""One on-disk run format. Check identity before reading or repairing checkpoints."""

from pathlib import Path
import re

from common.io_utils import atomic_write_jsonl, load_json, required_jsonl, sha256_json, validate_run_id

RUN_SCHEMA = 5
STAGES = ("stage1", "stage2", "stage3")
VOTING_VERSION = "skill-trf-half-consensus-fallback-v4-iou"
REFLECTION_CHECKPOINT = 2


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def require_run(manifest, mode, branch=None):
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
    baseline = mode in ("self_annotation", "inference")
    key, other = ("compatibility", "settings") if baseline else ("settings", "compatibility")
    settings = manifest.get(key)
    if not isinstance(settings, dict) or other in manifest:
        raise ValueError(f"Incompatible {mode} settings. Use a new run-id.")

    # Only structural identifiers used by this mode belong in a run header.
    expected = {}
    if not baseline:
        expected["parser_version"] = PARSER_VERSION
    if mode == "multi_sample":
        expected["voting_version"] = VOTING_VERSION
    if mode == "self_reflection" and branch == "trf":
        expected["reflection_version"] = REFLECTION_CHECKPOINT
    if mode == "trf_interaction" and settings.get("variant") == "all":
        expected["reflection_checkpoint_version"] = REFLECTION_CHECKPOINT
    if any(type(manifest.get(k)) is not type(v) or manifest[k] != v for k, v in expected.items()):
        raise ValueError(f"Incompatible {mode} run. Use a new run-id.")
    for block, allowed in ((manifest, {"schema_version", *expected}),
                           (settings, {"parser_version"} if mode == "inference" else set())):
        if any(name.endswith("version") and name not in allowed for name in block):
            raise ValueError("Incompatible run metadata. Use a new run-id.")
    if mode == "inference" and settings.get("parser_version") != PARSER_VERSION:
        raise ValueError("Invalid inference parser or settings. Use a new run-id.")
    provider = manifest.get("provider")
    if ("model" in manifest or not isinstance(provider, dict)
            or provider.keys() - {"name", "resolved", "api_key", "base_url"}
            or provider.get("resolved") not in ("qwen", "openai")):
        raise ValueError("Missing or invalid resolved provider. Use a new run-id.")
    for key in ("template_sha256", "prompts_sha256"):
        if not valid_digest(manifest.get(key)):
            raise ValueError(f"Missing or invalid {key}. Use a new run-id.")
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


def checkpoint_identity(manifest):
    """Only immutable, result-affecting fields belong to a run's checkpoint identity."""
    keys = ("schema_version", "run_id", "mode", "branch", "settings", "compatibility", "sources", "sources_config",
            "input_sha256", "template_sha256", "prompts_sha256", "groups", "retrieval",
            "offline_reaggregation", "reaggregation_source",
            "parser_version", "voting_version", "reflection_version", "reflection_checkpoint_version")
    return sha256_json({**{k: manifest[k] for k in keys if k in manifest},
                        "provider": manifest["provider"]["resolved"]})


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
    """Publish a projection and keep its digest with the manifest written last."""
    if not isinstance(rows, list):
        rows = list(rows)
    digest = sha256_json(rows)
    atomic_write_jsonl(root / name, rows)
    manifest.setdefault("results_sha256", {})[name] = digest


def published_result(root, manifest, name):
    """Verify only a consumed file, using the same parsed records that go downstream."""
    rows = required_jsonl(root, name)
    hashes = manifest.get("results_sha256")
    if not isinstance(hashes, dict) or hashes.get(name) != sha256_json(list(rows.values())):
        raise ValueError(f"Published result differs from {root}: {name}. Republish the source run.")
    return rows


def read_baseline(root: Path, branch: str):
    return require_run(load_json(root / "manifest.json"), "inference", branch)


def baseline_prompts(root: Path, manifest, templates=None):
    path = root / "prompts" / "records.json"
    if not path.is_file():
        raise ValueError(f"Missing baseline prompt snapshot: {path}")
    records = load_json(path)
    check_snapshot(manifest, records)
    if templates is not None:
        check_template(manifest, templates)
    return records


def published_prompt_hashes(rows):
    return {str(r["idx"]): sha256_json(r["prompts"]) for r in rows}


def check_published_prompt(manifest, idx, prompts):
    # Only check selected conversations. Unused or failed queries need no prompts.
    hashes = manifest.get("published_prompt_hashes")
    if not isinstance(hashes, dict) or hashes.get(str(idx)) != sha256_json(prompts):
        raise ValueError(f"Published prompts changed at idx={idx}. Use a new run-id.")


def prompt_hashes(templates, prompts):
    """Hash template content independently of its location and the frozen input data."""
    return {"template_sha256": sha256_json(templates), "prompts_sha256": sha256_json(prompts)}


def check_snapshot(manifest, prompts):
    if manifest.get("prompts_sha256") != sha256_json(prompts):
        raise ValueError("Frozen prompts changed. Use a new run-id.")


def check_template(manifest, templates):
    if manifest.get("template_sha256") != sha256_json(templates):
        raise ValueError("Prompt template changed. Use a new run-id.")


def check_prompts(manifest, templates, prompts):
    check_snapshot(manifest, prompts)
    check_template(manifest, templates)
