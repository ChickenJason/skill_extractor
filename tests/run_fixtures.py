"""Current-format headers for isolated offline experiments."""

from common.io_utils import atomic_write_json, atomic_write_jsonl, load_json, read_jsonl, sha256_file, sha256_json
from common.skill_spans import PARSER_VERSION
from common.run_contract import (
    RUN_SCHEMA, REFLECTION_CHECKPOINT, VOTING_VERSION, bind_checkpoint, checked_checkpoint,
    checkpoint_identity, inference_inputs, interaction_input_digest,
)


def header(mode="inference", branch=None, records=()):
    if mode == "inference":
        metadata = {"input_sha256": sha256_json(inference_inputs(records))}
    elif mode in ("multi_sample", "self_reflection", "trf_interaction"):
        metadata = {"input_sha256": interaction_input_digest(records)}
    elif mode == "bidirectional":
        from bidirectional_interaction.sources import input_digest
        metadata = {"input_sha256": input_digest(records)}
    else:
        metadata = {}
    return {
        "schema_version": RUN_SCHEMA, "mode": mode, "run_id": "fixture",
        **({"branch": branch} if branch else {}),
        "provider": {"resolved": "qwen"},
        **({"parser_version": PARSER_VERSION} if mode != "self_annotation" else {}),
        **({"voting_version": VOTING_VERSION} if mode == "multi_sample" else {}),
        **({"reflection_version": REFLECTION_CHECKPOINT} if (
            (mode == "self_reflection" and branch == "trf")
            or (mode == "trf_interaction" and branch is None)
        ) else {}),
        **metadata,
    }


def use_legacy_prompt_header(root):
    """Simulate a pre-change run with its original configuration and bound checkpoints."""
    manifest = load_json(root / "manifest.json")
    original = manifest["config_sha256"]
    if manifest["mode"] == "bidirectional":
        snapshot = load_json(root / "input_snapshot.json")
        manifest["input_sha256"] = sha256_json(snapshot)
        prompts = snapshot["records"]
    else:
        prompts = read_jsonl(root / "prompts.jsonl")
    manifest.update(template_sha256="a" * 64, prompts_sha256=sha256_json(prompts))
    manifest["config_sha256"] = checkpoint_identity(manifest)
    rows = read_jsonl(root / "checkpoints.jsonl")
    atomic_write_jsonl(root / "checkpoints.jsonl", [
        bind_checkpoint(checked_checkpoint(row, original), manifest["config_sha256"]) for row in rows
    ])
    atomic_write_json(root / "manifest.json", manifest)


def publish_decisions(path, audit=None, **kwargs):
    rows = read_jsonl(path)
    digest = rows[0].get("source_sha256", "a" * 64)
    for row in rows:
        row.update(record_id=str(row["idx"]), dataset_id="fixture")
        row.setdefault("source_sha256", digest)
    atomic_write_jsonl(path, rows)
    manifest = {
        **header("self_annotation"), "status": "completed", "run_id": path.parent.parent.name,
        "settings": {"dataset_id": "fixture", "input_sha256": digest, "selected_count": len(rows)},
        "decisions_sha256": sha256_file(path), **kwargs,
        **({"audit_sha256": sha256_file(audit)} if audit else {}),
    }
    manifest["config_sha256"] = checkpoint_identity(manifest)
    atomic_write_json(path.parent.parent / "manifest.json", manifest)


def comparable_bytes(path):
    """Verify the exact run-specific digest, then compare every other byte across runs."""
    data = path.read_bytes()
    if path.name not in ("checkpoints.jsonl", "checkpoint_updates.jsonl"):
        return data
    root = path.parent
    group = ""
    if path.name == "checkpoint_updates.jsonl":
        group = "multi_sample_all"
    elif not (root / "manifest.json").is_file():
        root, group = root.parent, root.name
    identity = load_json(root / "manifest.json")["config_sha256"]
    for row in read_jsonl(path):
        digest = row.pop("checkpoint_sha256")
        assert digest == sha256_json([identity, group, row])
        data = data.replace(digest.encode(), b"<verified digest>", 1)
    return data


def publish_results(root):
    """Finish an explicit synthetic publication. Corruption tests edit files after this."""
    manifest = load_json(root / "manifest.json")
    manifest["config_sha256"] = checkpoint_identity(manifest)
    manifest["results_sha256"] = {
        path.relative_to(root).as_posix(): sha256_json(read_jsonl(path))
        for path in root.rglob("*.jsonl")
        if path.name in ("predictions.jsonl", "statuses.jsonl", "process.jsonl")
    }
    atomic_write_json(root / "manifest.json", manifest)
