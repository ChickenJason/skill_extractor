"""One on-disk run format. Check identity before reading or repairing checkpoints."""

import re
from pathlib import Path

from common.consensus import check_consensus
from common.io_utils import (
    atomic_write_jsonl,
    load_json,
    require,
    required_jsonl,
    sha256_json,
    validate_run_id,
)
from common.qwen_runtime import validate_settings


def annotation_identity_settings(settings):
    return {k: v for k, v in settings.items() if k not in (
        "input_path", "prompt_input_path", "source_raw_path", "source_manifest_path")}


def annotation_settings(manifest):
    settings = manifest["settings"]
    fields = {"dataset_id", "input_sha256", "selected_count", "selected_indexes_sha256",
              "selected_sentences_sha256", "limit", "model", "generation"}
    if manifest.get("run_kind") == "offline_reaggregation":
        fields.update({"source_run_id", "source_attempts_sha256", "source_raw_path", "source_raw_sha256",
                       "source_manifest_path", "source_manifest_sha256", "network_called"})
    else:
        fields.update({"input_path", "prompt_input_path"})
    check_fields(settings, fields | {"aggregation", "aggregation_sha256"}, "annotation settings")
    check_consensus(settings, allowed_fields=fields)
    return settings


def check_annotation(manifest):
    settings = annotation_settings(manifest)
    kind = manifest.get("run_kind")
    offline = kind == "offline_reaggregation"
    require(kind in ("online", "offline_reaggregation") and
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
REVISION_WINDOW = 2
REVISION_MAX_CHANGES = 3
REVISION_MAX_RETURNS = 2


def revision_config():
    """Fixed limits and units for replaying a revision round."""
    return {"window_rounds": REVISION_WINDOW,
            "max_changes": REVISION_MAX_CHANGES, "max_returns": REVISION_MAX_RETURNS,
            "budget": {"unit": "utf8_bytes", "limit": 640}}


def validate_revision_config(settings):
    config = settings.get("revision_memory")
    require(settings.get("reflection_workspace") == "revision_focus"
            and config == revision_config()
            and all(type(v) is int for k, v in config.items() if k != "budget")
            and type(config["budget"]["limit"]) is int,
            "Incompatible reflection workspace or revision memory configuration")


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


BRANCHES = {"trf", "helpfulness"}
_REQUEST = {"model", "generation", "limit"}
_COMMON = {"mode", "run_id", "provider", "settings"}
_INPUT = {"input_sha256", "config_sha256"}
_LOG = {"checkpoint_progress", "created_at"}
_PUBLICATION = {"results_sha256", "performance"}
_TIMES = {"resumed_at", "completed_at"}

# Required at first publication, followed by fields written later in the run.
_RUN_FIELDS = {
    "self_annotation": (
        {"run_kind", "publication_status", "created_at", "config_sha256"},
        {"summary", "completed_at", "failed_at", "error", "results_sha256"},
    ),
    # Published baseline rows can supply evidence without a run-level status or summary.
    "inference": (
        _LOG | {"branch", "input_sha256", "vector_dimension", "eligible_examples"},
        _PUBLICATION | _TIMES | {"status", "config_sha256", "query_updates", "summary"},
    ),
    "multi_sample": (
        _INPUT | {"branch", "sources", "run_kind", "round", "round_sha256", "checkpoint_progress"},
        _PUBLICATION | {"summary"},
    ),
    "self_reflection": (
        _INPUT | {"branch", "sources", "groups", "usage_all_attempts", "usage_requests", "checkpoint_progress"},
        _PUBLICATION,
    ),
    "trf_interaction": (
        _INPUT | _LOG | {"branch", "sources", "groups", "retrieval"},
        _TIMES | {"summary", "results_sha256"},
    ),
    "bidirectional": (
        _INPUT | _LOG | {"sources"},
        _PUBLICATION | {"completed_at", "usage_summary"},
    ),
    "fusion": (
        _INPUT | _LOG | {"sources", "sources_config", "planned_logical_calls"},
        _PUBLICATION | {"usage_summary", "statuses", "partial_inputs", "completed_at"},
    ),
}


def check_fields(value, required, label, *, optional=frozenset()):
    require(isinstance(value, dict), f"Incompatible {label}: expected an object")
    missing = required - value.keys()
    extra = value.keys() - required - optional
    if missing or extra:
        raise ValueError(f"Incompatible {label} fields: missing {sorted(missing)}, unexpected {sorted(extra)}. Use a new run-id.")


def _check_header_fields(manifest, mode):
    required, optional = _RUN_FIELDS[mode]
    required = required | _COMMON
    if mode != "inference":
        required.add("status")
    if mode in ("self_annotation", "multi_sample"):
        kind = manifest.get("run_kind")
        require(kind in ("online", "offline_reaggregation"), f"Incompatible {mode} run_kind")
        if mode == "self_annotation":
            if kind == "online":
                optional = optional | {"resumed_at", "performance", "rounds", "checkpoint_progress",
                                       "raw_sha256", "attempts_sha256", "postprocessing"}
            else:
                required.add("network_called")
                optional = optional | {"source_unchanged"}
        elif kind == "offline_reaggregation":
            required.add("reaggregation_source")
    if mode == "trf_interaction" and manifest["settings"].get("variant") == "all":
        required.add("reflection_usage")
    check_fields(manifest, required, f"{mode} run", optional=optional)


def _check_paths(sources, branches, fields):
    check_fields(sources, branches, "run sources")
    for branch, source in sources.items():
        check_fields(source, fields, f"{branch} source")
        require(isinstance(source["path"], str) and source["path"].strip(), "Incompatible source path")
        if "run_id" in fields:
            require(isinstance(source["run_id"], str) and source["run_id"], "Missing source run ID")


def _check_sampling(manifest, branch):
    from common.sampling import check_settings

    _check_paths(manifest["sources"], {branch}, {"path"})
    check_settings(manifest["settings"], branch)
    if manifest["run_kind"] == "offline_reaggregation":
        source = manifest["reaggregation_source"]
        check_fields(source, {"path", "run_id", "source_status", "recovered_interruption",
                              "files", "config_sha256"}, "reaggregation source")
        require(source["source_status"] in ("completed", "completed_with_errors", "running")
                and source["recovered_interruption"] is (source["source_status"] == "running")
                and valid_digest(source["config_sha256"]) and isinstance(source["files"], dict)
                and all(valid_digest(value) for value in source["files"].values())
                and all(isinstance(source[key], str) and source[key] for key in ("path", "run_id")),
                "Invalid reaggregation source")


def _check_interaction(manifest, mode, branch):
    from trf_interaction.core import groups

    settings = manifest["settings"]
    variant, scope = settings.get("variant"), settings.get("scope")
    standalone = mode == "self_reflection"
    if standalone:
        require(variant == "self_reflection" and (branch == "trf" or scope == "all"),
                "Incompatible reflection workspace or scope")
        _check_paths(manifest["sources"], {branch} if scope == "all" else BRANCHES, {"path"})
    else:
        require(branch == "trf" and variant in ("evidence", "evidence_answer", "all"),
                "Incompatible interaction variant")
        _check_paths(manifest["sources"], BRANCHES, {"path", "manifest"})
        for name, source in manifest["sources"].items():
            require_run(source["manifest"], "inference", name)
        check_fields(manifest["retrieval"], {"ranking_rule", "neighbors", "examples", "tie_break"},
                     "interaction retrieval")
    require(manifest["groups"] == groups(variant, scope), "Incompatible reflection groups")
    if settings.get("reflection_workspace") == "revision_focus":
        _validate_revision_run(manifest, mode, branch)
    check_interaction_settings(settings)


def check_interaction_settings(settings):
    """The same request is frozen in the mixed interaction snapshot and manifest."""
    fields = _REQUEST | {"variant", "scope", "reflection_rounds"}
    if settings.get("variant") in ("self_reflection", "all"):
        fields.add("reflection_workspace")
        strategy = settings.get("reflection_workspace")
        require(strategy in ("latest", "revision_focus"), "Incompatible reflection workspace")
        if strategy == "revision_focus":
            fields.add("revision_memory")
        rounds = settings.get("reflection_rounds")
        require(type(rounds) is int and rounds >= 0, "Invalid reflection round configuration")
    else:
        require(settings.get("reflection_rounds") is None, "Unexpected reflection rounds")
    check_fields(settings, fields, "interaction settings")
    validate_settings(settings)


def _check_bidirectional(manifest):
    from bidirectional_interaction.revision import (
        WORKSPACES,
        validate_bidirectional_revision_config,
    )

    settings = manifest["settings"]
    workspace = settings.get("interaction_workspace")
    require(workspace in WORKSPACES, "Missing or invalid interaction workspace")
    fields = {"interaction_rounds", "limit", "branches", "interaction_workspace"}
    if workspace == "revision_focus":
        fields.add("revision_memory")
        validate_bidirectional_revision_config(settings)
    check_fields(settings, fields, "bidirectional settings")
    check_fields(settings["branches"], BRANCHES, "bidirectional branches")
    for config in settings["branches"].values():
        check_fields(config, {"model", "generation"}, "branch settings")
        validate_settings(config)
    _check_paths(manifest["sources"], BRANCHES, {"path", "run_id"})


def _check_fusion(manifest):
    from common.sampling import check_settings

    check_fields(manifest["settings"], _REQUEST, "fusion settings")
    validate_settings(manifest["settings"])
    sources = manifest["sources"]
    check_fields(sources, BRANCHES, "fusion sources")
    for branch, source in sources.items():
        require(isinstance(source, dict) and source.get("mode") in (
            "inference", "multi_sample", "self_reflection", "bidirectional"), "Incompatible fusion source mode")
        fields = {"mode", "path", "run_id"}
        if source["mode"] == "multi_sample":
            fields.update({"settings", "config_sha256", "input_sha256", "results_sha256"})
        check_fields(source, fields, f"frozen {branch} source")
        if source["mode"] == "multi_sample":
            check_settings(source["settings"], branch)
        require(all(isinstance(source[k], str) and source[k] for k in ("path", "run_id")),
                "Invalid frozen source identity")


def require_run_header(manifest, mode, branch=None):
    """Check only the contract of the requested mode, before any checkpoint repair."""
    from common.provenance import check_inference_source

    require(isinstance(manifest, dict) and mode in _RUN_FIELDS and manifest.get("mode") == mode,
            f"Incompatible {mode} run. Use a new run-id.")
    require(manifest.get("branch") == branch and (branch is None or branch in BRANCHES),
            f"Wrong branch for {branch or mode}. Use a new run-id.")
    require(manifest.get("status") != "preview", "Preview runs cannot resume or supply results. Use a new run-id.")
    require(isinstance(manifest.get("run_id"), str), "Missing run ID. Use a new run-id.")
    validate_run_id(manifest["run_id"])
    settings = manifest.get("settings")
    require(isinstance(settings, dict), f"Incompatible {mode} settings. Use a new run-id.")
    _check_header_fields(manifest, mode)
    published = manifest.get("results_sha256")
    require(not isinstance(published, dict) or
            all(isinstance(k, str) and Path(k).name != "prompts.jsonl" for k in published),
            f"Incompatible {mode} prompt metadata. Rebuild the source with a new run-id.")
    provider = manifest["provider"]
    check_fields(provider, {"resolved"}, "provider", optional={"name", "api_key", "base_url"})
    require(provider["resolved"] in ("qwen", "openai"), "Missing or invalid resolved provider. Use a new run-id.")
    if mode == "self_annotation":
        annotation_settings(manifest)
        return manifest
    if "status" in manifest:
        require(manifest["status"] in ("prepared", "running", "completed", "completed_with_errors"),
                f"Incompatible {mode} status")
    require(valid_digest(manifest["input_sha256"]), f"Incompatible {mode} input_sha256. Rebuild with a new run-id.")
    if mode == "inference":
        check_inference_source(settings, branch)
    elif mode == "multi_sample":
        _check_sampling(manifest, branch)
    elif mode in ("self_reflection", "trf_interaction"):
        _check_interaction(manifest, mode, branch)
    elif mode == "bidirectional":
        _check_bidirectional(manifest)
    else:
        _check_fusion(manifest)
    return manifest


def require_run(manifest, mode, branch=None):
    require_run_header(manifest, mode, branch)
    # A run may not have published anything yet. Reject damaged catalogues
    # before even repairing a torn log, compacting a snapshot or calling a model.
    hashes = manifest.get("results_sha256", {})
    error = "Invalid results_sha256 in run manifest"
    require(isinstance(hashes, dict) and all(valid_digest(value) for value in hashes.values()), error)
    if mode == "self_annotation":
        from self_annotator.records import ARTIFACTS

        require(hashes.keys() <= set(ARTIFACTS), error)
        check_annotation(manifest)
    else:
        require(all(name.endswith(".jsonl") for name in hashes), error)
        if mode == "inference":
            check_identity(manifest)
    return manifest


def checkpoint_identity(manifest):
    """Only immutable, result-affecting fields belong to a run's checkpoint identity."""
    keys = ("run_id", "mode", "run_kind", "branch", "settings", "sources", "sources_config",
            "input_sha256", "groups", "retrieval", "reaggregation_source")
    payload = {k: manifest[k] for k in keys if k in manifest}
    if manifest.get("mode") == "self_annotation":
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
    if manifest.get("mode") == "inference" and manifest.get("branch") == "helpfulness" and name == "process.jsonl":
        fields = {"idx", "retrieval", "responses", "parsed", "created_at", "example_id_map", "retrieval_source"}
        require(all(row.keys() <= fields for row in rows.values()), "Unexpected Helpfulness process fields")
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
    if manifest.get("branch") == "helpfulness":
        fields = {"idx", "sentence", "prompts", "query_decision", "retrieval", "retrieval_source",
                  "example_id_map", "max_reason_words"}
        require(all(row.keys() <= fields for row in records), "Unexpected Helpfulness prompt fields")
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
