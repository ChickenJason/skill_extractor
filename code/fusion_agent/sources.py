"""Load each expert's current predictions and statuses without opening parent runs."""

import json
from pathlib import Path
from common.consensus.config import consensus_scope
from common.provenance import PROMPT_SCHEMA
from common.io_utils import sha256_json
from common.run_contract import (VOTING_VERSION, check_identity, published_result, valid_digest)
from common.sampling import check_settings
from common.sampling_lifecycle import OUTPUTS

from common.qwen_runtime import validate_settings
from bidirectional_interaction.prompts import BRANCHES
from common.io_utils import load_json, require, required_jsonl, resolve_project_path
from common.run_contract import RUN_SCHEMA, require_run_header
from common.skill_spans import PARSER_VERSION, canonical_prediction
from fusion_agent.aggregation import aligned_records

GROUPS = {"inference": "", "multi_sample": "multi_sample_all",
          "self_reflection": "self_reflection_all"}
STATUSES = {"complete", "pending", "format_error", "request_error",
            "skipped_abstained", "skipped_source_invalid", "technical_error"}


def _unique_fields(pairs):
    # json.loads would otherwise silently use the last directory for the same expert.
    fields = {}
    for key, value in pairs:
        require(key not in fields, f"Duplicate source: {key}")
        fields[key] = value
    return fields


def _directories(project_root, config_path):
    config = json.loads(config_path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)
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
        check_settings(settings, branch)
        require(manifest.get("status") in ("completed", "completed_with_errors"),
                "Sampling source is not published")
    if mode != "inference":
        parents = manifest.get("sources")
        required = BRANCHES if shared else (branch,)
        require(isinstance(parents, dict) and all(isinstance(parents.get(b), dict) for b in required),
                f"{branch}: missing baseline source")
    if shared:
        require(isinstance(settings.get("branches"), dict), "Missing bidirectional branch settings")
        settings = settings["branches"].get(branch)
    validate_settings(settings)
    return settings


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
        status = state["status"]
        valid, invalid = audit.get("valid_votes"), audit.get("invalid_votes")
        require(type(valid) is int and type(invalid) is int and min(valid, invalid) >= 0
                and valid + invalid == settings["samples"]
                and state.get("has_errors") is (invalid > 0)
                and audit.get("final_status") == status and "final_source" in audit
                and audit.get("consensus_status") in ("accepted", "negative", "unsolved", "abstained")
                and type(audit.get("baseline_eligible")) is bool and "no_prediction_reason" in audit
                and all(type(audit.get(key)) is int and audit[key] >= 0
                        for key in ("no_skill_votes", "has_skill_votes"))
                and audit["no_skill_votes"] + audit["has_skill_votes"] == valid,
                f"Inconsistent sampling audit idx={idx}")
        errors += int(invalid > 0)
        source = audit["final_source"]
        if status == "technical_error":
            require(source is None and valid == 0 and audit.get("baseline_eligible") is False
                    and audit.get("consensus_status") == "abstained"
                    and audit.get("fallback_used") is False
                    and audit.get("no_prediction_reason") == "no_valid_sample_or_baseline",
                    f"Invalid sampling technical_error idx={idx}")
            missing.append(idx)
        else:
            expected = ("baseline" if not valid else
                        "consensus" if audit.get("consensus_status") in ("accepted", "negative")
                        else "answer_vote")
            require(status == "complete" and source == expected and audit.get("no_prediction_reason") is None
                    and (valid or audit.get("baseline_eligible") is True)
                    and audit.get("fallback_used") is (source != "consensus"),
                    f"Invalid sampling source idx={idx}")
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
        require(source.get("voting_version") == VOTING_VERSION and source.get("run_id") and
                source.get("schema_version") == RUN_SCHEMA and source.get("parser_version") == PARSER_VERSION
                and valid_digest(source.get("input_sha256")) and valid_digest(source.get("config_sha256")) and
                all(valid_digest(source.get("results_sha256", {}).get(f"multi_sample_all/{name}"))
                    for name in OUTPUTS), "Incompatible frozen sampling evidence")
        check_settings(source["settings"], branch)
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
            "parser_version": PARSER_VERSION, "schema_version": RUN_SCHEMA,
            "prompt_schema": PROMPT_SCHEMA[branch],
        }
        if mode == "multi_sample":
            sources[branch].update(settings=settings[branch], config_sha256=manifest["config_sha256"],
                                   input_sha256=manifest["input_sha256"],
                                   results_sha256=manifest["results_sha256"])
        for key in ("voting_version", "reflection_version"):
            if key in manifest:
                sources[branch][key] = manifest[key]

    # Validate all shared sentences before applying the limit to the sorted union.
    records = aligned_records(results)
    require(records, "Both source runs have no sentences to adjudicate")
    if audits:
        for record in records:
            record["sampling_evidence"] = {
                b: {k: rows[record["idx"]][k] for k in ("final_source", "no_prediction_reason")}
                for b, rows in audits.items() if record["idx"] in rows
            }
    snapshot = {"schema_version": RUN_SCHEMA, "records": records[:limit]}
    return snapshot, sources, settings["trf"], manifests[roots["trf"]]["provider"]["resolved"]
