"""One on-disk run format. Check identity before reading or repairing checkpoints."""

from pathlib import Path
import re

from common.io_utils import load_json, sha256_json

RUN_SCHEMA = 3


def require_run(manifest, mode, branch=None):
    if (not isinstance(manifest, dict)
            or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != RUN_SCHEMA
            or manifest.get("mode") != mode):
        raise ValueError(f"Incompatible {mode} run. Use a new run-id.")
    if manifest.get("branch") != branch:
        raise ValueError(f"Wrong branch for {branch or mode}. Use a new run-id.")
    if manifest.get("status") == "preview":
        raise ValueError("Preview runs cannot resume or supply results. Use a new run-id.")
    provider = manifest.get("provider")
    if not isinstance(provider, dict) or provider.get("resolved") not in ("qwen", "openai"):
        raise ValueError("Missing or invalid resolved provider. Use a new run-id.")
    for key in ("template_sha256", "prompts_sha256"):
        if not isinstance(manifest.get(key), str) or not re.fullmatch(r"[a-f0-9]{64}", manifest[key]):
            raise ValueError(f"Missing or invalid {key}. Use a new run-id.")
    return manifest


def read_baseline(root: Path, branch: str):
    manifest = require_run(load_json(root / "manifest.json"), "inference", branch)
    if not isinstance(manifest.get("compatibility"), dict):
        raise ValueError("Missing inference settings. Use a new run-id.")
    return manifest


def baseline_prompts(root: Path, manifest, templates):
    path = root / "prompts" / "records.json"
    if not path.is_file():
        raise ValueError(f"Missing baseline prompt snapshot: {path}")
    records = load_json(path)
    check_prompts(manifest, templates, records)
    return records


def annotation_source(path: Path):
    """Only completed annotation runs may supply decisions to retrieval and TRF."""
    manifest = require_run(load_json(path.parent.parent / "manifest.json"), "self_annotation")
    if manifest.get("status") not in ("completed", "completed_with_errors"):
        raise ValueError("Expected completed self-annotation decisions")
    return manifest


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
