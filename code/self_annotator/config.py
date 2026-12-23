"""Current annotation configuration and identity checks."""

from pathlib import Path
from typing import Any

from common.io_utils import build_self_annotation_run_paths, load_json, resolve_project_path
from common.run_contract import require_run
from common.qwen_runtime import resolve_provider

ANNOTATION_SCHEMA = "skill-inline-span-v1"
CONSENSUS_SCHEMA = "span-xmlc-majority-iou-v3"
MODEL_FIELDS = {"model", "generation", "provider"}
CONFIG_FIELDS = MODEL_FIELDS | {
    "schema_version", "module", "annotation_schema", "consensus_schema",
    "prompt", "aggregation", "output",
}


def validate_aggregation(aggregation: dict[str, Any]) -> None:
    """Validate the five-answer reference rates shared by all three branches."""
    vote_fields = {
        "min_valid_samples": 3,
        "min_has_skill_votes": 3,
        "min_no_skill_votes": 4,
        "min_exact_candidate_votes": 3,
        "min_exact_accept_votes": 3,
        "min_family_candidate_votes": 3,
        "hard_match_family_votes": 3,
    }
    for field, expected in vote_fields.items():
        if type(aggregation.get(field)) is not int or aggregation[field] != expected:
            raise ValueError(f"aggregation.{field} must be exactly {expected}")

    hard_match = aggregation.get("hard_match")
    if not isinstance(hard_match, dict):
        raise TypeError("aggregation.hard_match must be an object")
    expected_hard_match_fields = {"overlap_metric", "selection_rule", "iou_threshold"}
    if set(hard_match) != expected_hard_match_fields:
        raise ValueError(
            "aggregation.hard_match fields must be exactly "
            f"{sorted(expected_hard_match_fields)}"
        )
    if hard_match["overlap_metric"] != "character_iou":
        raise ValueError("aggregation.hard_match.overlap_metric must be 'character_iou'")
    if hard_match["selection_rule"] != "overlap_votes":
        raise ValueError("aggregation.hard_match.selection_rule must be 'overlap_votes'")
    threshold = hard_match["iou_threshold"]
    if type(threshold) not in (int, float) or not 0 < threshold <= 1:
        raise ValueError("aggregation.hard_match.iou_threshold must be in (0, 1]")


def default_aggregation() -> dict[str, Any]:
    """Read only the voting policy. No model or provider settings are needed."""
    path = Path(__file__).resolve().parents[2] / "config" / "annotation_defaults.json"
    aggregation = load_json(path)["aggregation"]
    validate_aggregation(aggregation)
    return aggregation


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


def load_config(path: Path) -> dict[str, Any]:
    """Expand one sibling defaults file. The effective settings define the run."""
    config = load_json(path)
    if not isinstance(config, dict):
        raise TypeError("Expected a configuration object")
    if "defaults" in config:
        defaults = load_json(path.with_name(config.pop("defaults")))
        if not isinstance(defaults, dict):
            raise TypeError("Expected a defaults object")
        for key, value in config.items():
            if isinstance(value, dict) and isinstance(defaults.get(key), dict):
                value = {**defaults[key], **value}
            defaults[key] = value
        config = defaults
    validate_structure(config)
    resolve_provider(config)
    return config


def load_annotation_run(project_root: Path, config_path: Path, run_id: str):
    config = load_config(resolve_project_path(project_root, config_path))
    paths = build_self_annotation_run_paths(project_root, config["output"], run_id)
    manifest = require_run(load_json(paths.manifest), "self_annotation")
    if manifest.get("run_id") != run_id:
        raise ValueError("Run ID differs from the annotation manifest")
    settings = manifest["settings"]
    for field in ("annotation_schema", "consensus_schema", "aggregation"):
        if settings.get(field) != config[field]:
            raise ValueError(f"Run {field} differs from the active configuration")
    return config, paths, manifest
