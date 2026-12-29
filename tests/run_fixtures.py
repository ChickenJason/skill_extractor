"""Current-format headers for isolated offline experiments."""

from copy import deepcopy

from common.io_utils import atomic_write_json, atomic_write_jsonl, load_json, read_jsonl, sha256_file, sha256_json
from common.run_contract import (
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
    if mode not in ("multi_sample", "self_reflection"):
        metadata["created_at"] = "2026-01-01T00:00:00Z"
    if mode in ("inference", "self_reflection", "bidirectional", "multi_sample"):
        metadata["checkpoint_progress"] = {}
    if mode == "inference":
        metadata.update(vector_dimension=2, eligible_examples=2)
    elif mode == "multi_sample":
        metadata.update(run_kind="online", round={"id": 1, "targets": []}, round_sha256="a" * 64)
    elif mode == "self_reflection":
        metadata.update(groups=["self_reflection_all"], usage_all_attempts={}, usage_requests=[])
    elif mode == "bidirectional":
        metadata["usage_summary"] = {}
    return {
        "mode": mode, "run_id": "fixture", "status": "completed",
        **({"branch": branch} if branch else {}),
        "provider": {"resolved": "qwen"}, **metadata,
    }


def with_extra_field(manifest, path, field, value=True):
    """Recompute the relevant digests so a damaged header fails its structural checks."""
    damaged = deepcopy(manifest)
    target = damaged
    for key in path:
        target = target[key]
    target[field] = value
    damaged["config_sha256"] = checkpoint_identity(damaged)
    if damaged["mode"] == "multi_sample":
        damaged["round_sha256"] = sha256_json([damaged["config_sha256"], damaged["round"]])
    return damaged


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
    value.update(parameters={}, corpus={}, inputs={})
    value["annotation"] = annotation_origin(load_json(decisions.parent.parent / "manifest.json"))
    atomic_write_json(path, value)
    atomic_write_json(metadata_path(vector_path),
                      vector_metadata(vector_path, [r["word"] for r in value["trfs"]], 2))


def publish_samples(path, rows, valid_counts=None):
    """Five parsed positions, including a 2:3 disagreement for unsolved fixture rows."""
    samples = []
    for row in rows:
        idx, sentence, status = row["idx"], row["sentence"], row["status"]
        count = (valid_counts or {}).get(idx, 2 if status == "abstained" else 5)
        for pos in range(5):
            spans = row.get("accepted_span_details", [])
            if status == "unsolved" and pos < 2:
                spans = [{"start": 0, "end": len(sentence), "text": sentence}]
            samples.append(dict(idx=idx, sentence=sentence, sample_index=pos,
                                request_status="ok" if pos < count else "failed",
                                parse_status="ok" if pos < count else "failed",
                                annotation={"has_skill": int(bool(spans)), "spans": spans}
                                if pos < count else None))
    output = path.parent.parent / "parsed/samples.jsonl"
    atomic_write_jsonl(output, samples)
    return sha256_file(output)


def publish_decisions(path, audit=None, **kwargs):
    from common.consensus import frozen_consensus
    from self_annotator.records import ARTIFACTS
    rows = read_jsonl(path)
    if "parsed_sha256" not in kwargs and any(row["status"] == "unsolved" for row in rows):
        kwargs["parsed_sha256"] = publish_samples(path, rows)
    digest = rows[0].get("source_sha256", "a" * 64)
    for row in rows:
        row.update(record_id=str(row["idx"]), dataset_id="fixture")
        row.setdefault("source_sha256", digest)
    atomic_write_jsonl(path, rows)
    manifest = {
        **header("self_annotation"), "status": "completed", "run_id": path.parent.parent.name,
        "publication_status": "published", "run_kind": "offline_reaggregation", "network_called": False,
        "settings": {"dataset_id": "fixture", "input_sha256": digest, "selected_count": len(rows),
                     "generation": {"samples": 5}, "model": {"name": "mock"},
                     "source_run_id": "parent", "source_raw_sha256": "b"*64,
                     "source_raw_path": "raw", "source_manifest_path": "source", "network_called": False,
                     "limit": None,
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


def publish_targets(source, statuses=None):
    """Publish a separate test-set annotation. Never use labels from the input."""
    import re
    path = source.parent / "targets/selected/decisions.jsonl"
    rows = []
    for item in load_json(source):
        idx, sentence = item["idx"], item["sentence"]
        hits = [{"start": m.start(), "end": m.end(), "text": m.group()}
                for m in re.finditer("SQL|Python", sentence)]
        status = (statuses or {}).get(idx, "accepted" if hits else "negative")
        rows.append({"idx": idx, "sentence": sentence, "status": status,
                     "source_sha256": sha256_file(source),
                     "accepted_span_details": hits if status == "accepted" else []})
    atomic_write_jsonl(path, rows)
    publish_decisions(path)
    return path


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


def inference_source(branch, *, ranking_rule="exact_votes"):
    from common.provenance import ranking_metadata
    upstream = {"annotation": origin(), "query_annotation": origin()}
    if branch == "trf":
        upstream["trf"] = {"annotation": origin(), "trf_sha256": "b"*64,
                           "vectors_sha256": "c"*64, "metadata_sha256": "d"*64}
    paths = ["query_input", "demo_input", "demo_embeddings", "query_embeddings", "decisions"]
    if branch == "trf":
        paths.extend(("trf_input", "trf_embeddings"))
    if ranking_rule != "exact_votes":
        paths.append("uncertainty_audit")
    extra = {"trf_top_k": 3} if branch == "trf" else {"source": "direct"}
    return {"upstream": upstream, "stage1_max_tokens": 1024, "limit": None, "config_path": "config.json",
            "inputs": {name: {"path": name} for name in paths},
            "retrieval": {"neighbors": 50, "examples": 16, "ranking_rule": ranking_rule,
                          **ranking_metadata(ranking_rule), **extra}}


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
    manifest["settings"].update(**frozen_consensus(), upstream=inference_source(branch)["upstream"],
                                stage1_max_tokens=1024,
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
