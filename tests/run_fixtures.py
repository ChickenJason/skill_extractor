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


def origin():
    from common.consensus import frozen_consensus
    return {"run_id": "fixture", "dataset_id": "fixture", "selected_count": 1,
            **{key: "a"*64 for key in ("input_sha256", "selected_indexes_sha256",
                                      "selected_sentences_sha256", "decisions_sha256", "audit_sha256")},
            **frozen_consensus()}


def trf_metadata(path, vector_path, decisions):
    from common.provenance import annotation_origin
    from embedding.embed_trfs import metadata_path, vector_metadata
    value = load_json(path)
    value["annotation"] = annotation_origin(load_json(decisions.parent.parent / "manifest.json"))
    atomic_write_json(path, value)
    atomic_write_json(metadata_path(vector_path),
                      vector_metadata(vector_path, [r["word"] for r in value["trfs"]], 2))


def publish_decisions(path, audit=None, **kwargs):
    from common.run_contract import SLOT_SCHEMA
    from common.consensus import frozen_consensus
    from self_annotator.parse_answers import PARSER_VERSION as PARSER
    from self_annotator.records import ARTIFACTS
    rows = read_jsonl(path)
    digest = rows[0].get("source_sha256", "a" * 64)
    for row in rows:
        row.update(record_id=str(row["idx"]), dataset_id="fixture")
        row.setdefault("source_sha256", digest)
    atomic_write_jsonl(path, rows)
    manifest = {
        **header("self_annotation"), "status": "completed", "run_id": path.parent.parent.name,
        "publication_status": "published", "run_kind": "offline_reaggregation",
        "settings": {"dataset_id": "fixture", "input_sha256": digest, "selected_count": len(rows),
                     "parser": PARSER, "sampling_schema": SLOT_SCHEMA,
                     "annotation_schema": "skill-inline-span-v1",
                     "generation": {"samples": 5}, "model": {"name": "mock"},
                     "source_run_id": "parent", "source_raw_sha256": "b"*64,
                     "source_manifest_sha256": "c"*64, "source_attempts_sha256": "d"*64,
                     "selected_indexes_sha256": sha256_json([r["idx"] for r in rows]),
                     "selected_sentences_sha256": sha256_json(sorted((r["idx"], r["sentence"]) for r in rows)),
                     **frozen_consensus()},
        **{key: "a"*64 for key in ARTIFACTS},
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


def inference_source(branch):
    from common.provenance import PROMPT_SCHEMA
    upstream = {"annotation": origin()}
    if branch == "trf":
        upstream["trf"] = {"annotation": origin(), "trf_sha256": "b"*64,
                           "vectors_sha256": "c"*64, "metadata_sha256": "d"*64}
    return {"upstream": upstream, "prompt_schema": PROMPT_SCHEMA[branch]}


def publish_results(root):
    """Finish an explicit synthetic publication. Corruption tests edit files after this."""
    manifest = load_json(root / "manifest.json")
    manifest["config_sha256"] = checkpoint_identity(manifest)
    manifest["results_sha256"] = {
        path.relative_to(root).as_posix(): sha256_json(read_jsonl(path))
        for path in root.rglob("*.jsonl")
        if path.name in ("predictions.jsonl", "statuses.jsonl", "process.jsonl", "voting_audit.jsonl")
    }
    atomic_write_json(root / "manifest.json", manifest)


def rebind_sampling_inputs(source, prompts, root, frozen):
    """Exercise record validation even when both input digests match the edited data."""
    atomic_write_json(source / "prompts/records.json", prompts)
    atomic_write_json(root / "input_snapshot.json", frozen)
    for path, digest in ((source, sha256_json(inference_inputs(prompts))),
                         (root, interaction_input_digest(frozen["records"]))):
        manifest = load_json(path / "manifest.json")
        manifest["input_sha256"] = digest
        atomic_write_json(path / "manifest.json", manifest)
        publish_results(path)


def publish_sampling_fixture(root, branch, manifest):
    from common.consensus import frozen_consensus
    from common.sampling_lifecycle import project
    group = root / "multi_sample_all"
    rows = read_jsonl(group / "predictions.jsonl")
    indexes = [r["idx"] for r in rows]
    missing = [r["idx"] for r in rows if r["prediction"] is None]
    manifest["settings"].update(**frozen_consensus(), **inference_source(branch),
                                samples=1, variant="multi_sample", scope="all", limit=None,
                                source_count=len(rows), selected_count=len(rows),
                                selected_indexes_sha256=sha256_json(indexes),
                                baseline_run_id="parent", baseline_sha256="e"*64)
    manifest.update(status="completed_with_errors" if missing else "completed",
                    summary=dict(complete_count=len(rows)-len(missing),
                                 uncovered_indexes=missing, technical_error_count=len(missing)))
    atomic_write_json(root / "manifest.json", manifest)
    outputs = []
    for row in rows:
        failed = row["prediction"] is None
        record = {**row, "baseline_prediction": None, "baseline_status": "pending"}
        slot = dict(idx=row["idx"], sample_id=1, round_id=1, prediction=row["prediction"],
                    status="request_error" if failed else "complete",
                    error=dict(stage="stage1", type="TimeoutError", message="timeout") if failed else None)
        outputs.append(project(record, [slot], manifest))
    atomic_write_jsonl(group / "statuses.jsonl", [x[1] for x in outputs])
    atomic_write_jsonl(group / "voting_audit.jsonl", [x[2] for x in outputs])
