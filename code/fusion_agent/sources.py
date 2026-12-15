"""Load one published prediction set per expert without opening any parent runs."""

import json
from pathlib import Path

from bidirectional_interaction.prompts import BRANCHES, canonical_prediction, require
from bidirectional_interaction.sources import required_jsonl, validate_settings
from common.io_utils import load_json, resolve_project_path
from common.run_contract import RUN_SCHEMA, require_run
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
    if mode == "bidirectional":
        require_run(manifest, mode)
        parents = manifest.get("sources")
        require(isinstance(parents, dict) and all(isinstance(parents.get(b), dict) for b in BRANCHES),
                f"{branch}: expected a bidirectional run with both experts")
    else:
        require(isinstance(mode, str) and mode in GROUPS, f"{branch}: unsupported mode {mode!r}")
        require_run(manifest, mode, branch)
        if mode == "inference":
            require(isinstance(manifest.get("compatibility"), dict), f"{branch}: missing inference settings")
        else:
            sources = manifest.get("sources")
            require(isinstance(sources, dict) and isinstance(sources.get(branch), dict),
                    f"{branch}: missing baseline source")
    return mode


def _predictions(root, statuses):
    rows = required_jsonl(root, "predictions.jsonl")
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


def _trf_settings(manifest, mode):
    if mode == "inference":
        settings = manifest["compatibility"]
    else:
        settings = manifest.get("settings")
        if mode == "bidirectional":
            branches = settings.get("branches") if isinstance(settings, dict) else None
            require(isinstance(branches, dict), "Missing bidirectional branch settings")
            settings = branches.get("trf")
    validate_settings(settings)
    return settings, manifest["provider"]["resolved"]


def freeze_sources(project_root: Path, config_path: Path, limit: int | None = None):
    roots = _directories(project_root, config_path)
    manifests = {root: load_json(root / "manifest.json") for root in set(roots.values())}
    modes = {b: _check_manifest(b, manifests[roots[b]]) for b in BRANCHES}
    require(roots["trf"] != roots["helpfulness"] or modes["trf"] == "bidirectional",
            "Only bidirectional runs may supply both experts")
    settings, provider = _trf_settings(manifests[roots["trf"]], modes["trf"])

    results, sources, statuses = {}, {}, {}
    for branch, root in roots.items():
        mode = modes[branch]
        manifest = manifests[root]
        group = root / (branch if mode == "bidirectional" else GROUPS[mode])
        status_root = root if mode == "bidirectional" else group
        if status_root not in statuses:
            statuses[status_root] = required_jsonl(status_root, "statuses.jsonl")
        results[branch] = _predictions(group, statuses[status_root])

        metadata = manifest["compatibility"] if mode == "inference" else manifest
        sources[branch] = {
            "mode": mode, "path": str(root), "run_id": manifest.get("run_id"),
            "parser_version": metadata.get("parser_version"),
        }
        for key in ("schema_version", "sampling_version", "voting_version", "reflection_version"):
            if key in manifest:
                sources[branch][key] = manifest[key]

    # Validate all shared sentences before applying the limit to the sorted union.
    records = aligned_records(results)
    require(records, "Both source runs have no sentences to adjudicate")
    snapshot = {"schema_version": RUN_SCHEMA, "records": records[:limit]}
    return snapshot, sources, settings, provider
