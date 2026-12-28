"""Current annotation configuration and identity checks."""

import json
from pathlib import Path
from typing import Any

from common.consensus.config import SCHEMA, aggregation_digest, consensus_scope, current_rules, unique_fields
from common.io_utils import build_self_annotation_run_paths, load_json, resolve_project_path
from common.qwen_runtime import resolve_provider

ANNOTATION_SCHEMA = "skill-inline-span-v1"
MODEL_FIELDS = {"model", "generation", "provider"}
CONFIG_FIELDS = MODEL_FIELDS | {
    "schema_version", "module", "annotation_schema", "consensus_schema",
    "prompt", "aggregation", "output",
}


def validate_structure(config: dict[str, Any]) -> None:
    if not isinstance(config, dict):
        raise TypeError("Expected a configuration object")
    if missing := CONFIG_FIELDS - config.keys():
        raise KeyError(f"Missing config fields: {sorted(missing)}")
    if extra := config.keys() - CONFIG_FIELDS:
        raise ValueError(f"Unexpected config fields: {sorted(extra)}")
    if (type(config["schema_version"]) is not int or config["schema_version"] != 1
            or config["module"] != "self_annotator"):
        raise ValueError("Expected the current self_annotator config format")
    prompt = config["prompt"]
    if not (isinstance(prompt, dict) and set(prompt) == {"template"}
            and isinstance(prompt["template"], str) and prompt["template"].strip()):
        raise ValueError("prompt requires a template path")
    if config["annotation_schema"] != ANNOTATION_SCHEMA:
        raise ValueError("Invalid annotation schema")
    if current_rules().digest != aggregation_digest(config):
        raise ValueError("Invalid consensus configuration")


def _model_config(path):
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    if not isinstance(value, dict):
        raise TypeError("Expected a configuration object")
    if {"consensus_schema", "aggregation", "aggregation_sha256"} & value.keys():
        raise ValueError("Consensus settings belong only in config/consensus.json")
    return value


@consensus_scope()
def load_config(path: Path) -> dict[str, Any]:
    """Expand one sibling defaults file. The effective settings define the run."""
    config = _model_config(path)
    if "defaults" in config:
        defaults = _model_config(path.with_name(config.pop("defaults")))
        for key, value in config.items():
            if isinstance(value, dict) and isinstance(defaults.get(key), dict):
                value = {**defaults[key], **value}
            defaults[key] = value
        config = defaults
    config.update(consensus_schema=SCHEMA, aggregation=dict(current_rules().raw))
    validate_structure(config)
    resolve_provider(config)
    return config


@consensus_scope()
def load_annotation_run(project_root: Path, config_path: Path, run_id: str):
    from self_annotator.records import verify_publication

    config = load_config(resolve_project_path(project_root, config_path))
    paths = build_self_annotation_run_paths(project_root, config["output"], run_id)
    manifest = load_json(paths.manifest)
    verify_publication(manifest)
    if manifest.get("run_id") != run_id:
        raise ValueError("Run ID differs from the annotation manifest")
    settings = manifest["settings"]
    for field in ("annotation_schema", "consensus_schema", "aggregation"):
        if settings.get(field) != config[field]:
            raise ValueError(f"Run {field} differs from the active configuration")
    return config, paths, manifest
