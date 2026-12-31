"""Load each expert's current predictions and statuses without opening parent runs."""

import json
from functools import partial
from pathlib import Path
from common.consensus.config import consensus_scope
from common.revision_runner import check_workspace_snapshot
from common.run_contract import check_fields, check_identity, published_result, require_run_header, valid_digest
from common.sampling_lifecycle import OUTPUTS, validate_sampling_audit

from bidirectional_interaction.prompts import BRANCHES
from bidirectional_interaction.revision import check_bidirectional_snapshot
from common.io_utils import (
    load_json, require, required_jsonl, resolve_project_path, sha256_json, unique_fields,
)
from common.skill_spans import canonical_prediction
from fusion_agent.aggregation import aligned_records

GROUPS = {"inference": "", "multi_sample": "multi_sample_all",
          "self_reflection": "self_reflection_all"}
STATUSES = {"complete", "pending", "format_error", "request_error",
            "skipped_abstained", "skipped_source_invalid", "technical_error"}


def _directories(project_root, config_path):
    config = json.loads(
        config_path.read_text(encoding="utf-8"), object_pairs_hook=partial(unique_fields, label="source"),
    )
    require(isinstance(config, dict) and set(config) == set(BRANCHES),
            "Sources config requires exactly two directories: trf and helpfulness")
    roots = {}
    for branch in BRANCHES:
        value = config[branch]
        require(isinstance(value, str) and value.strip(),
                f"Expected a non-empty directory for {branch}")
        roots[branch] = resolve_project_path(project_root, value).resolve()
    return roots


def _check_manifest(branch, manifest):
    require(isinstance(manifest, dict), f"{branch}: invalid manifest")
    mode = manifest.get("mode")
    shared = mode == "bidirectional"
    require(isinstance(mode, str) and (shared or mode in GROUPS),
            f"{branch}: unsupported mode {mode!r}")
    require_run_header(manifest, mode, None if shared else branch)
    settings = manifest["settings"]
    if mode == "multi_sample":
        check_identity(manifest)
        require(manifest.get("status") in ("completed", "completed_with_errors"),
                "Sampling source is not published")
    return settings["branches"][branch] if shared else settings


def _predictions(root, rows, statuses):
    require(rows.keys() == statuses.keys(), f"{root}: prediction/status indices differ")
    results = {}
    for idx, row in rows.items():
        sentence = row.get("sentence")
        require(isinstance(sentence, str) and sentence.strip()
                and "<skill>" not in sentence and "</skill>" not in sentence,
                f"{root}: invalid target idx={idx}")
        status = statuses[idx].get("status")
        require(isinstance(status, str) and status in STATUSES and "prediction" in row,
                f"{root}: invalid record idx={idx}")
        spans = None
        if status == "complete":
            require(statuses[idx].get("error") is None, f"{root}: error on complete idx={idx}")
            try:
                spans = canonical_prediction(sentence, row["prediction"])["spans"]
            except ValueError as exc:
                raise ValueError(f"{root}: idx={idx}: {exc}") from exc
        else:
            require(row["prediction"] is None, f"{root}: unfinished prediction idx={idx}")
        results[idx] = {"sentence": sentence, "spans": spans, "status": status}
    return results


def _sampling_source(root, manifest, group):
    rows, statuses, audits = [published_result(root, manifest, f"{group}/{name}") for name in OUTPUTS]
    settings = manifest["settings"]
    indexes = sorted(rows)
    require(rows.keys() == statuses.keys() == audits.keys()
            and len(rows) == settings["selected_count"]
            and sha256_json(indexes) == settings["selected_indexes_sha256"],
            "Sampling source coverage differs")
    missing, errors = [], 0
    for idx in indexes:
        state, audit = statuses[idx], audits[idx]
        source = validate_sampling_audit(idx, state, audit, settings["samples"])
        errors += int(state["has_errors"])
        if source is None:
            missing.append(idx)
    summary = manifest.get("summary", {})
    require(summary.get("uncovered_indexes") == missing and
            summary.get("complete_count") == len(rows)-len(missing) and
            summary.get("technical_error_count") == len(missing) and
            (manifest["status"] == "completed") == (errors == 0),
            "Sampling coverage summary differs")
    return _predictions(root, rows, statuses), audits


@consensus_scope()
def check_frozen_sampling(manifest, records):
    for branch in BRANCHES:
        source = manifest["sources"][branch]
        if source["mode"] != "multi_sample":
            continue
        require(source.get("run_id")
                and valid_digest(source.get("input_sha256")) and valid_digest(source.get("config_sha256")) and
                all(valid_digest(source.get("results_sha256", {}).get(f"multi_sample_all/{name}"))
                    for name in OUTPUTS), "Incompatible frozen sampling evidence")
        for record in records:
            status = record["source_statuses"][branch]
            spans = record["predictions"][branch]
            evidence = record.get("sampling_evidence", {}).get(branch)
            if status == "missing":
                require(spans is None and evidence is None, "Invalid missing sampling source")
                continue
            require(isinstance(evidence, dict) and set(evidence) == {"final_source", "no_prediction_reason"} and (
                (status == "technical_error" and spans is None and evidence["final_source"] is None
                 and evidence["no_prediction_reason"] == "no_valid_sample_or_baseline") or
                (status == "complete" and spans is not None and evidence["no_prediction_reason"] is None
                 and evidence["final_source"] in ("baseline", "answer_vote", "consensus"))),
                "Invalid frozen sampling evidence")


@consensus_scope()
def freeze_sources(project_root: Path, config_path: Path, limit: int | None = None):
    roots = _directories(project_root, config_path)
    manifests = {root: load_json(root / "manifest.json") for root in set(roots.values())}
    settings = {b: _check_manifest(b, manifests[root]) for b, root in roots.items()}

    for root, manifest in manifests.items():
        if manifest["mode"] == "inference":
            continue
        snapshot = load_json(root / "input_snapshot.json")
        if manifest["mode"] == "self_reflection":
            check_workspace_snapshot(manifest["settings"], snapshot, fields={"records"})
        elif manifest["mode"] == "bidirectional":
            check_bidirectional_snapshot(manifest["settings"], snapshot)
        else:
            check_fields(snapshot, {"records"}, "source snapshot")
        require(isinstance(snapshot["records"], list), "Invalid source snapshot records")

    results, sources, statuses, audits = {}, {}, {}, {}
    for branch, root in roots.items():
        manifest = manifests[root]
        mode = manifest["mode"]
        group = root / (branch if mode == "bidirectional" else GROUPS[mode])
        status_root = root if mode == "bidirectional" else group
        if mode == "multi_sample":
            results[branch], audits[branch] = _sampling_source(root, manifest, GROUPS[mode])
        else:
            if status_root not in statuses:
                statuses[status_root] = required_jsonl(status_root, "statuses.jsonl")
            rows = required_jsonl(group, "predictions.jsonl")
            results[branch] = _predictions(group, rows, statuses[status_root])

        sources[branch] = {
            "mode": mode, "path": str(root), "run_id": manifest["run_id"],
        }
        if mode == "multi_sample":
            sources[branch].update(settings=settings[branch], config_sha256=manifest["config_sha256"],
                                   input_sha256=manifest["input_sha256"],
                                   results_sha256=manifest["results_sha256"])

    # Validate all shared sentences before applying the limit to the sorted union.
    records = aligned_records(results)
    require(records, "Both source runs have no sentences to adjudicate")
    if audits:
        for record in records:
            record["sampling_evidence"] = {
                b: {k: rows[record["idx"]][k] for k in ("final_source", "no_prediction_reason")}
                for b, rows in audits.items() if record["idx"] in rows
            }
    snapshot = {"records": records[:limit]}
    return snapshot, sources, settings["trf"], manifests[roots["trf"]]["provider"]["resolved"]
