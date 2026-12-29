"""One on-disk run format. Check identity before reading or repairing checkpoints."""

from pathlib import Path
import re

from common.consensus import check_consensus
from common.io_utils import require, atomic_write_jsonl, load_json, required_jsonl, sha256_json, validate_run_id

RUN_SCHEMA = 6
SLOT_SCHEMA = "slot-attempts-v1"


def annotation_identity_settings(settings):
    return {k: v for k, v in settings.items() if k not in (
        "input_path", "prompt_input_path", "source_raw_path", "source_manifest_path")}


def check_annotation(manifest):
    settings = manifest["settings"]
    check_consensus(settings)
    kind = manifest.get("run_kind")
    offline = kind == "offline_reaggregation"
    require(kind in ("online", "offline_reaggregation") and
            settings.get("sampling_schema") == SLOT_SCHEMA and
            type(settings.get("selected_count")) is int and settings["selected_count"] >= 0 and
            isinstance(settings.get("generation"), dict) and
            type(settings["generation"].get("samples")) is int and
            settings["generation"]["samples"] == 5 and isinstance(settings.get("model"), dict) and
            settings.get("dataset_id") and valid_digest(settings.get("input_sha256")) and
            valid_digest(settings.get("selected_indexes_sha256")) and
            valid_digest(settings.get("selected_sentences_sha256")),
            "Incompatible self-annotation protocol. Use a new run-id.")
    if offline:
        require(settings.get("source_run_id") and all(valid_digest(settings.get(k)) for k in (
            "source_raw_sha256", "source_manifest_sha256", "source_attempts_sha256")),
            "Missing reaggregation source identity")
    check_identity(manifest)
    phase = manifest.get("publication_status")
    require(manifest.get("status") in ("prepared", "running", "failed", "completed", "completed_with_errors")
            and phase in ("collecting", "postprocessing", "published") and
            (phase == "published") == (manifest["status"] in ("completed", "completed_with_errors")),
            "Inconsistent annotation publication status")

STAGES = ("stage1", "stage2", "stage3")
REFLECTION_STAGES = ("stage2", "stage3")
VOTING_VERSION = "skill-span-exact-first-fallback-v1"
REFLECTION_CHECKPOINT = 3
REVISION_CHECKPOINT = 4
REVISION_WINDOW = 2
REVISION_MAX_CHANGES = 3
REVISION_MAX_RETURNS = 2


def revision_config():
    """The v4 format fixes these limits, including the unit used to replay a round."""
    return {"version": 1, "window_rounds": REVISION_WINDOW,
            "max_changes": REVISION_MAX_CHANGES, "max_returns": REVISION_MAX_RETURNS,
            "budget": {"unit": "utf8_bytes", "limit": 640}}


def validate_revision_config(settings):
    config = settings.get("revision_memory")
    require(settings.get("reflection_workspace") == "revision_focus"
            and config == revision_config()
            and all(type(v) is int for k, v in config.items() if k != "budget")
            and type(config["budget"]["limit"]) is int,
            "Incompatible reflection workspace or revision memory configuration")


# Existing TRF callers use these names. Both branches use the same v4 limits.
TRF_REVISION_CHECKPOINT = REVISION_CHECKPOINT
TRF_REVISION_WINDOW = REVISION_WINDOW
TRF_MAX_CHANGES = REVISION_MAX_CHANGES
TRF_MAX_RETURNS = REVISION_MAX_RETURNS
trf_revision_config = revision_config
validate_trf_revision = validate_revision_config


def _validate_revision_run(manifest, mode, branch):
    settings = manifest["settings"]
    sources = manifest.get("sources")
    source = sources.get(branch) if isinstance(sources, dict) else None
    require(isinstance(source, dict), "Incompatible reflection workspace source")
    if branch == "helpfulness":
        allowed = (mode == settings.get("variant") == "self_reflection"
                   and settings.get("scope") == "all"
                   and manifest.get("groups") == ["self_reflection_all"]
                   and set(sources) == {"helpfulness"}
                   and isinstance(source.get("path"), str) and source["path"].strip())
    else:
        allowed = branch == "trf" and (mode, settings.get("variant")) in (
            ("self_reflection", "self_reflection"), ("trf_interaction", "all"))
    require(allowed, "Incompatible reflection workspace for this mode, branch or source")
    validate_revision_config(settings)


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def require_run_header(manifest, mode, branch=None):
    """Validate the run format, branch and provider independently of stored digests."""
    from common.provenance import PROMPT_SCHEMA, check_inference_source, validate_retrieval
    from common.skill_spans import PARSER_VERSION

    if (not isinstance(manifest, dict) or manifest.get("mode") != mode
            or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != RUN_SCHEMA):
        actual = manifest.get("schema_version") if isinstance(manifest, dict) else None
        raise ValueError(f"Incompatible {mode} run: found schema {actual!r}, expected {RUN_SCHEMA}. "
                         "Rebuild the source with a new run-id.")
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
    if mode == "self_reflection" or (
        mode == "trf_interaction" and settings.get("variant") == "all"
    ):
        expected["reflection_version"] = REFLECTION_CHECKPOINT
    if "reflection_workspace" in settings or "revision_memory" in settings:
        _validate_revision_run(manifest, mode, branch)
        expected["reflection_version"] = REVISION_CHECKPOINT
    if any(type(manifest.get(k)) is not type(v) or manifest[k] != v for k, v in expected.items()):
        actual = {key: manifest.get(key) for key in expected}
        raise ValueError(f"Incompatible {mode} run: found {actual}, expected {expected}. "
                         "Rebuild the source with a new run-id.")
    retired = {"template_sha256", "prompts_sha256", "prompt_sha256", "published_prompt_hashes", "prompt_input_sha256"}
    published = manifest.get("results_sha256")
    require(retired.isdisjoint(manifest) and retired.isdisjoint(settings)
            and not (isinstance(published, dict) and any(Path(k).name == "prompts.jsonl" for k in published)),
            f"Incompatible {mode} prompt metadata. Rebuild the source with a new run-id.")
    if mode != "self_annotation":
        require(valid_digest(manifest.get("input_sha256")),
                f"Incompatible {mode} input_sha256. Rebuild with a new run-id.")
    if mode == "inference":
        check_inference_source(settings, branch)
        validate_retrieval(settings.get("retrieval"))
    if mode in ("bidirectional", "fusion"):
        sources = manifest.get("sources")
        require(isinstance(sources, dict) and sources.keys() == PROMPT_SCHEMA.keys() and all(
            isinstance(sources[b], dict) and sources[b].get("prompt_schema") == schema
            for b, schema in PROMPT_SCHEMA.items()
        ), f"Incompatible {mode} source prompt_schema. Rebuild with a new run-id.")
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
    if mode == "self_annotation":
        check_annotation(manifest)
    if mode == "inference":
        check_identity(manifest)
    return manifest


def checkpoint_identity(manifest):
    """Only immutable, result-affecting fields belong to a run's checkpoint identity."""
    keys = ("schema_version", "run_id", "mode", "branch", "settings", "sources", "sources_config",
            "input_sha256", "groups", "retrieval",
            "offline_reaggregation", "reaggregation_source",
            "parser_version", "voting_version", "reflection_version")
    payload = {k: manifest[k] for k in keys if k in manifest}
    if manifest.get("mode") == "self_annotation":
        payload["run_kind"] = manifest.get("run_kind")
        payload["settings"] = annotation_identity_settings(manifest["settings"])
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
    if Path(name).name != "prompts.jsonl":
        manifest.setdefault("results_sha256", {})[name] = sha256_json(rows)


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
    require(manifest.get("input_sha256") == interaction_input_digest(records),
            "Frozen input data changed. Use a new run-id.")


def baseline_prompts(root: Path, manifest):
    path = root / "prompts" / "records.json"
    if not path.is_file():
        raise ValueError(f"Missing baseline prompt snapshot: {path}")
    records = load_json(path)
    if manifest.get("input_sha256") != sha256_json(inference_inputs(records)):
        raise ValueError("Baseline queries or retrieval evidence changed. Use a new run-id.")
    # Later annotations are append-only. The original input identity still binds every
    # earlier attempt, and each newly activated query binds its own amendment.
    updates = manifest.get("query_updates", {})
    require(isinstance(updates, dict), "Invalid deferred annotation updates")
    if updates:
        by_idx = {str(row["idx"]): row for row in records}
        for key, update in updates.items():
            require(key in by_idx and isinstance(update, dict), "Unknown deferred query")
            apply_query_update(by_idx[key], update, manifest)
    return records


def apply_query_update(record, update, manifest):
    idx = record["idx"]
    data = checked_checkpoint(update.copy(), manifest["config_sha256"], "query_update")
    require(record["query_decision"]["status"] == "abstained" and data["idx"] == idx
            and data["decision"]["status"] in ("accepted", "negative", "unsolved")
            and data["valid_votes"] == 5 and data["sentence"] == record["sentence"],
            f"Invalid deferred annotation idx={idx}")
    record.update(query_decision=data["decision"], updated_annotation=data["origin"],
                  query_update_sha256=update["checkpoint_sha256"])
    record["prompts"]["stage1"] = data["stage1"]
