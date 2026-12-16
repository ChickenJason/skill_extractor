"""Load one published prediction set per expert without opening any parent runs."""

import json
from pathlib import Path

from common.qwen_runtime import validate_settings
from bidirectional_interaction.prompts import BRANCHES
from common.io_utils import load_json, require, resolve_project_path
from common.run_contract import RUN_SCHEMA, check_identity, published_result, require_run
from common.skill_spans import PARSER_VERSION, canonical_prediction
from fusion_agent.aggregation import aligned_records

GROUPS = {"inference": "", "multi_sample": "multi_sample_all",
          "self_reflection": "self_reflection_all"}
STATUSES = {"complete", "pending", "format_error", "request_error",
            "skipped_source_invalid", "technical_error"}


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
    require_run(manifest, mode, None if shared else branch)
    settings = manifest["compatibility" if mode == "inference" else "settings"]
    if mode != "inference":
        check_identity(manifest)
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


def freeze_sources(project_root: Path, config_path: Path, limit: int | None = None):
    roots = _directories(project_root, config_path)
    manifests = {root: load_json(root / "manifest.json") for root in set(roots.values())}
    settings = {b: _check_manifest(b, manifests[root]) for b, root in roots.items()}

    results, sources, statuses = {}, {}, {}
    for branch, root in roots.items():
        manifest = manifests[root]
        mode = manifest["mode"]
        group = root / (branch if mode == "bidirectional" else GROUPS[mode])
        status_root = root if mode == "bidirectional" else group
        if status_root not in statuses:
            key = (status_root / "statuses.jsonl").relative_to(root).as_posix()
            statuses[status_root] = published_result(root, manifest, key)
        key = (group / "predictions.jsonl").relative_to(root).as_posix()
        results[branch] = _predictions(group, published_result(root, manifest, key), statuses[status_root])

        sources[branch] = {
            "mode": mode, "path": str(root), "run_id": manifest["run_id"],
            "parser_version": PARSER_VERSION, "schema_version": RUN_SCHEMA,
        }
        for key in ("voting_version", "reflection_version"):
            if key in manifest:
                sources[branch][key] = manifest[key]

    # Validate all shared sentences before applying the limit to the sorted union.
    records = aligned_records(results)
    require(records, "Both source runs have no sentences to adjudicate")
    snapshot = {"schema_version": RUN_SCHEMA, "records": records[:limit]}
    return snapshot, sources, settings["trf"], manifests[roots["trf"]]["provider"]["resolved"]
