"""Validate available baseline artifacts and freeze their exact original conversations."""

from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
from typing import Any

from common.io_utils import load_json, read_jsonl, utc_now
from common.skill_spans import PARSER_VERSION
from demo_retrieval.ranking import RANKING_RULES, RANKING_VERSION
from trf_interaction.core import SCHEMA_VERSION, PROMPT_VERSION, span_keys

SOURCE_BRANCHES = ("trf", "helpfulness")
STAGES = ("stage1", "stage2", "stage3")
RETRIEVAL_FIELDS = ("neighbors", "examples", "ranking_rule", "ranking_version", "tie_break")
DEMO_FIELDS = ("idx", "sentence", "decision_status", "similarity", "consistency")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def equivalent(left: Any, right: Any) -> bool:
    """Metadata tolerance only; integer IDs, booleans, strings and structure stay exact."""
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(equivalent(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(equivalent(a, b) for a, b in zip(left, right))
    if type(left) in (int, float) and type(right) in (int, float):
        return math.isfinite(left) and math.isfinite(right) and math.isclose(
            left, right, rel_tol=0, abs_tol=1e-12)
    return type(left) is type(right) and left == right


def indexed(rows: Any, label: str) -> dict[int, dict[str, Any]]:
    require(isinstance(rows, list), f"{label}: expected an array")
    result = {}
    for row in rows:
        require(isinstance(row, dict) and type(row.get("idx")) is int,
                f"{label}: invalid record/idx")
        require(row["idx"] not in result, f"{label}: duplicate idx={row['idx']}")
        result[row["idx"]] = row
    return result


def required_jsonl(root: Path, name: str) -> dict[int, dict[str, Any]]:
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"Required source file is missing: {path}")
    return indexed(read_jsonl(path), str(path))


def validate_parameters(value: Any) -> dict[str, Any]:
    require(isinstance(value, dict) and all(k in value for k in RETRIEVAL_FIELDS),
            "Missing retrieval parameters")
    result = {k: value[k] for k in RETRIEVAL_FIELDS}
    require(all(type(result[k]) is int and result[k] > 0 for k in ("neighbors", "examples"))
            and result["ranking_rule"] in RANKING_RULES
            and result["ranking_version"] == RANKING_VERSION
            and result["tie_break"] == "score_desc, similarity_desc, idx_asc",
            "Invalid or unsupported retrieval parameters")
    return result


def validate_generation(model: Any, generation: Any) -> None:
    require(isinstance(model, dict) and isinstance(model.get("name"), str)
            and bool(model["name"].strip()) and model.get("enable_thinking") is False
            and model.get("structured_output") is True, "Invalid model configuration")
    require(isinstance(generation, dict), "Invalid generation configuration")
    for key in ("max_tokens", "max_retries"):
        require(type(generation.get(key)) is int and generation[key] > 0, f"Invalid {key}")
    for key in ("temperature", "timeout_seconds"):
        require(type(generation.get(key)) in (int, float) and math.isfinite(generation[key]),
                f"Invalid {key}")
    require(generation["temperature"] >= 0 and generation["timeout_seconds"] > 0,
            "Invalid generation bounds")


def _finite_tree(value: Any) -> bool:
    if isinstance(value, dict):
        return all(_finite_tree(v) for v in value.values())
    if isinstance(value, list):
        return all(_finite_tree(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def demo_common(demo: dict[str, Any]) -> dict[str, Any]:
    return {k: demo[k] for k in DEMO_FIELDS}


def validate_demos(rows: Any, parameters: dict[str, Any]) -> None:
    """Check retrieval metadata; use upstream pseudo-labels without revalidating spans."""
    indexed(rows, "retrieval examples")
    for row in rows:
        require(all(k in row for k in DEMO_FIELDS), "Missing example metadata")
        require(isinstance(row["sentence"], str) and bool(row["sentence"].strip()),
                "Invalid example sentence")
        require(row["decision_status"] in ("accepted", "negative"), "Invalid example status")
        require(type(row["similarity"]) in (int, float) and math.isfinite(row["similarity"])
                and -1.00000001 <= row["similarity"] <= 1.00000001, "Invalid similarity")
        consistency = row["consistency"]
        require(isinstance(consistency, dict) and _finite_tree(consistency)
                and consistency.get("ranking_rule") == parameters["ranking_rule"]
                and isinstance(consistency.get("formula"), str)
                and type(consistency.get("score")) in (int, float)
                and consistency["score"] >= 0, "Invalid consistency metadata")


def _validate_retrieval(value: Any, query: dict[str, Any], params: dict[str, Any], *, pseudo: bool):
    require(isinstance(value, dict) and "nearest" in value and "demonstrations" in value,
            "Missing retrieval records")
    if "idx" in value:
        require(value["idx"] == query["idx"] and value.get("sentence") == query["sentence"],
                "Retrieval query does not match prediction query")
    for key in ("nearest", "demonstrations"):
        validate_demos(value[key], params)
    nearest, demos = value["nearest"], value["demonstrations"]
    require(len(nearest) <= params["neighbors"]
            and len(demos) == min(params["examples"], len(nearest)), "Invalid retrieval counts")
    by_id = {d["idx"]: d for d in nearest}
    for demo in demos:
        require(demo["idx"] in by_id and equivalent(demo_common(demo), demo_common(by_id[demo["idx"]])),
                "Selected example does not match nearest record")
        if pseudo:
            require(demo["pseudo_annotation"] == by_id[demo["idx"]]["pseudo_annotation"],
                    "Selected pseudo-label does not match nearest record")


def validate_state(state: dict[str, Any], query: dict[str, Any], branch: str) -> None:
    """Use saved predictions/scores; retain raw responses as conversation and audit data."""
    label = f"{branch} idx={query['idx']}"
    status, error = state.get("status"), state.get("error")
    require(status in ("complete", "format_error", "request_error", "pending"), f"{label}: invalid status")
    responses, parsed = state.get("responses"), state.get("parsed")
    require(isinstance(responses, dict) and set(responses) == set(STAGES)
            and isinstance(parsed, dict) and set(parsed) == set(STAGES), f"{label}: missing stage records")
    if status == "complete":
        require(error is None, f"{label}: complete query has an error")
        stop = 3
    elif status == "pending":
        # Baseline runners persist empty stage records until an attempt finishes.
        require(error is None and state.get("prediction") is None,
                f"{label}: pending query has a prediction or error")
        stop = 0
    else:
        require(isinstance(error, dict) and error.get("stage") in STAGES,
                f"{label}: missing error stage")
        require(all(isinstance(error.get(k), str) and bool(error[k].strip()) for k in ("type", "message")),
                f"{label}: invalid error details")
        if status == "format_error":
            allowed = ("stage3",) if branch == "trf" else ("stage2", "stage3")
            require(error["stage"] in allowed, f"{label}: unsupported terminal format error stage")
        stop = STAGES.index(error["stage"])
        require(state.get("prediction") is None, f"{label}: failed query has a prediction")
        require(parsed[error["stage"]] is None, f"{label}: failed stage has parsed data")
    for number, stage in enumerate(STAGES):
        raw = responses[stage]
        called = number < stop or (number == stop and status == "format_error")
        if called:
            require(isinstance(raw, dict) and isinstance(raw.get("content"), str),
                    f"{label}: missing original {stage} response")
        else:
            require(raw is None and parsed[stage] is None, f"{label}: unexpected later stage data")
    if branch == "trf":
        prompts = state.get("prompts")
        require(isinstance(prompts, dict) and set(prompts) == set(STAGES)
                and all(isinstance(p, str) and p.strip() for p in prompts.values()),
                f"{label}: missing original prompts")
    else:
        mapping = [{"example_id": n, "demo_idx": d["idx"]}
                   for n, d in enumerate(state["demonstrations"], 1)]
        require(state.get("example_id_map") == mapping, f"{label}: example ID mapping mismatch")


def derive_record(record: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    idx, sentence = record.get("idx"), record.get("sentence")
    require(type(idx) is int and isinstance(sentence, str) and bool(sentence.strip()), "Invalid query")
    for branch in SOURCE_BRANCHES:
        state = record[branch]
        if branch == "helpfulness" and state is None:
            continue
        validate_demos(state["demonstrations"], params)
        require(len(state["demonstrations"]) <= params["examples"], "Too many selected examples")
        validate_state(state, record, branch)
    trf, peer = record["trf"], record["helpfulness"]
    if peer is not None:
        require(equivalent([demo_common(d) for d in trf["demonstrations"]],
                           [demo_common(d) for d in peer["demonstrations"]]),
                f"idx={idx}: selected example order/content/consistency mismatch")
    reasons = [{"branch": branch, "status": record[branch]["status"], "error": record[branch]["error"]}
               for branch in SOURCE_BRANCHES
               if record[branch] is not None and record[branch]["status"] != "complete"]
    if peer is None:
        reasons.append({"branch": "helpfulness", "status": "missing", "error": None})
    eligible = not reasons
    history = []
    if trf["status"] == "complete":
        for stage in STAGES:
            history.extend([{"role": "user", "content": trf["prompts"][stage]},
                            {"role": "assistant", "content": trf["responses"][stage]["content"]}])
    return {**record, "eligible": eligible, "trf_eligible": trf["status"] == "complete",
            "ineligibility_reasons": reasons,
            "disagrees": (span_keys(trf["prediction"]) != span_keys(peer["prediction"])) if eligible else None,
            "trf_history": history}


def _load_source(root: Path, branch: str) -> dict[str, Any]:
    # Read once; retain this configuration in the frozen source snapshot.
    manifest = load_json(root / "manifest.json")
    settings = manifest.get("compatibility", {})
    parameters = validate_parameters(settings.get("retrieval"))
    predictions = required_jsonl(root, "predictions.jsonl")
    require(bool(predictions), f"{root}: empty source")
    statuses = required_jsonl(root, "statuses.jsonl")
    process = required_jsonl(root, "process.jsonl")
    require(predictions.keys() == statuses.keys() == process.keys(), f"{root}: query idx mismatch")
    # A running source may have no manifest summary, or one from an earlier write.
    # Query counts and eligibility come from the aligned per-query files instead.
    snapshots = {}
    if branch == "trf":
        # The prompt snapshot is the sole source of the original TRF user messages.
        snapshots = indexed(load_json(root / "prompts" / "records.json"), "TRF prompt snapshot")
        require(snapshots.keys() == predictions.keys(), "TRF prompt query mismatch")
    states = {}
    for idx, query in predictions.items():
        require(isinstance(query.get("sentence"), str) and "prediction" in query,
                f"{root}: invalid prediction record idx={idx}")
        item = process[idx]
        _validate_retrieval(item.get("retrieval"), query, parameters, pseudo=branch == "helpfulness")
        state = {"prompt_version": item.get("prompt_version"), "prediction": query["prediction"],
                 "status": statuses[idx].get("status"), "error": statuses[idx].get("error"),
                 "responses": item.get("responses"), "parsed": item.get("parsed"),
                 "demonstrations": item["retrieval"]["demonstrations"]}
        if branch == "trf":
            saved = snapshots[idx]
            require(saved.get("sentence") == query["sentence"]
                    and equivalent(saved.get("retrieval"), item["retrieval"]),
                    f"TRF idx={idx}: prompt snapshot/process mismatch")
            state["prompts"] = saved.get("prompts")
        else:
            state["example_id_map"] = item.get("example_id_map")
        validate_state(state, query, branch)
        states[idx] = state
    return {"root": root, "manifest": manifest, "parameters": parameters,
            "queries": predictions, "states": states}


def freeze_sources(trf_root: Path, helpfulness_root: Path | None = None, *, limit: int | None = None) -> dict[str, Any]:
    if limit is not None:
        require(type(limit) is int and limit > 0, "--limit must be positive")
    trf = _load_source(trf_root, "trf")
    peer = _load_source(helpfulness_root, "helpfulness") if helpfulness_root is not None else None
    if peer is not None:
        require(trf["queries"].keys() == peer["queries"].keys(), "Source query sets differ")
        require(trf["parameters"] == peer["parameters"], "Source retrieval parameters differ")
    records = []
    for idx in sorted(trf["queries"]):
        sentence = trf["queries"][idx]["sentence"]
        if peer is not None:
            require(sentence == peer["queries"][idx]["sentence"], f"Source query sentence differs idx={idx}")
        records.append(derive_record({"idx": idx, "sentence": sentence, "trf": trf["states"][idx],
                                      "helpfulness": peer["states"][idx] if peer else None}, trf["parameters"]))
    settings = trf["manifest"]["compatibility"]
    validate_generation(settings["model"], settings["generation"])
    return {"schema_version": SCHEMA_VERSION, "prompt_version": PROMPT_VERSION,
            "parser_version": PARSER_VERSION, "created_at": utc_now(), "limit": limit,
            "source_query_count": len(records), "parameters": trf["parameters"],
            "sources": {branch: {"path": str(source["root"].resolve()), "manifest": source["manifest"]}
                        for branch, source in (("trf", trf), ("helpfulness", peer)) if source is not None},
            "records": deepcopy(records[:limit] if limit is not None else records)}


def validate_snapshot(snapshot: Any) -> None:
    require(isinstance(snapshot, dict) and snapshot.get("schema_version") == SCHEMA_VERSION
            and snapshot.get("prompt_version") == PROMPT_VERSION
            and snapshot.get("parser_version") == PARSER_VERSION, "Unsupported interaction snapshot version")
    params = validate_parameters(snapshot.get("parameters"))
    rows = snapshot.get("records")
    by_id = indexed(rows, "frozen records")
    require(bool(rows) and list(by_id) == sorted(by_id), "Frozen queries must be nonempty and ordered")
    limit, count = snapshot.get("limit"), snapshot.get("source_query_count")
    require(type(count) is int and count >= len(rows)
            and (limit is None or type(limit) is int and limit > 0)
            and len(rows) == (count if limit is None else min(limit, count)), "Invalid frozen query counts")
    require(isinstance(snapshot.get("sources"), dict)
            and set(snapshot["sources"]) in ({"trf"}, set(SOURCE_BRANCHES)), "Invalid frozen sources")
    for branch in snapshot["sources"]:
        source = snapshot["sources"][branch]
        settings = source["manifest"]["compatibility"]
        require(isinstance(source.get("path"), str)
                and validate_parameters(settings.get("retrieval")) == params,
                "Invalid frozen source metadata")
    inherited = snapshot["sources"]["trf"]["manifest"]["compatibility"]
    validate_generation(inherited["model"], inherited["generation"])
    for row in rows:
        require((row.get("helpfulness") is not None) == ("helpfulness" in snapshot["sources"]),
                "Frozen source availability differs")
        require(derive_record(row, params) == row, f"Frozen eligibility/history differs idx={row['idx']}")
