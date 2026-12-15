"""Current annotation configuration and identity checks for standalone stages."""

from pathlib import Path
from typing import Any

from common.io_utils import build_self_annotation_run_paths, load_json, resolve_project_path
from common.run_contract import require_run

ANNOTATION_SCHEMA = "skill-inline-span-v1"
CONSENSUS_SCHEMA = "span-xmlc-majority-anchor-overlap-v2"
MODEL_FIELDS = {"model", "generation", "provider"}
CONFIG_FIELDS = MODEL_FIELDS | {
    "schema_version", "module", "annotation_schema", "consensus_schema",
    "input", "prompt", "aggregation", "output",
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
    if config["consensus_schema"] != CONSENSUS_SCHEMA:
        raise ValueError("Invalid consensus schema")


def load_inference_config(path: Path):
    """Baselines may use model settings alone or a current annotation config."""
    config = load_json(path)
    if not isinstance(config, dict) or config.keys() != MODEL_FIELDS:
        validate_structure(config)
    return config


def load_annotation_run(project_root: Path, config_path: Path, run_id: str):
    config = load_json(resolve_project_path(project_root, config_path))
    validate_structure(config)
    paths = build_self_annotation_run_paths(project_root, config["output"], run_id)
    manifest = require_run(load_json(paths.manifest), "self_annotation")
    if manifest.get("run_id") != run_id:
        raise ValueError("Run ID differs from the annotation manifest")
    settings = manifest["compatibility"]
    for field in ("annotation_schema", "consensus_schema", "aggregation"):
        if settings.get(field) != config[field]:
            raise ValueError(f"Run {field} differs from the active configuration")
    return config, paths, manifest
