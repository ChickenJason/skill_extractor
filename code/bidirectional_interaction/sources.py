"""Freeze both inference runs without importing either branch's retrieval machinery."""

from copy import deepcopy
import math
from pathlib import Path

from common.io_utils import load_json, read_jsonl
from bidirectional_interaction.prompts import BRANCHES, STAGES, canonical_prediction, require


def indexed(rows, label):
    require(isinstance(rows, list), f"{label}: expected an array")
    result = {}
    for row in rows:
        require(isinstance(row, dict) and type(row.get("idx")) is int,
                f"{label}: invalid record/idx")
        require(row["idx"] not in result, f"{label}: duplicate idx={row['idx']}")
        result[row["idx"]] = row
    return result


def required_jsonl(root, name):
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"Required file is missing: {path}")
    return indexed(read_jsonl(path), str(path))


def validate_settings(settings):
    require(isinstance(settings, dict), "Missing branch settings")
    model, generation = settings.get("model"), settings.get("generation")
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


def validate_record(record):
    sentence = record.get("sentence")
    require(type(record.get("idx")) is int and isinstance(sentence, str) and bool(sentence.strip()),
            "Invalid query")
    require("<skill>" not in sentence and "</skill>" not in sentence,
            "Target sentence contains reserved Skill tags")
    require(isinstance(record.get("branches"), dict) and set(record["branches"]) == set(BRANCHES),
            "Missing source branch")
    for branch in BRANCHES:
        source = record["branches"][branch]
        require(source["status"] in ("complete", "pending", "request_error", "format_error"),
                f"Unknown {branch} source status")
        if source["status"] != "complete":
            require(source["history"] == [] and source["prediction"] is None,
                    "Incomplete source has a history or prediction")
            continue
        require(source["error"] is None, "Completed source contains an error")
        canonical_prediction(sentence, source["prediction"])
        history = source["history"]
        require(isinstance(history, list) and len(history) == 6, "Missing three-stage history")
        for i, message in enumerate(history):
            require(isinstance(message, dict) and message.get("role") == ("user" if i % 2 == 0 else "assistant")
                    and isinstance(message.get("content"), str), "Invalid three-stage message")
            require(i % 2 == 1 or bool(message["content"].strip()), "Empty original prompt")
    require(type(record.get("eligible")) is bool and record["eligible"] == all(
        record["branches"][b]["status"] == "complete" for b in BRANCHES), "Invalid eligibility")


def _load_source(root, branch):
    manifest = load_json(root / "manifest.json")
    compatibility = manifest["compatibility"]
    settings = {key: deepcopy(compatibility[key]) for key in ("model", "generation")}
    validate_settings(settings)
    predictions = required_jsonl(root, "predictions.jsonl")
    statuses = required_jsonl(root, "statuses.jsonl")
    process = required_jsonl(root, "process.jsonl")
    # Helpfulness's actual Stage 3 prompt includes runtime ratings and is stored here.
    prompts = (indexed(load_json(root / "prompts/records.json"), "TRF prompt snapshot")
               if branch == "trf" else required_jsonl(root, "prompts.jsonl"))
    require(bool(predictions) and predictions.keys() == statuses.keys() == process.keys() == prompts.keys(),
            f"{branch}: source query sets differ or are empty")
    states = {}
    for idx, query in predictions.items():
        status = statuses[idx]["status"]
        history, prediction = [], None
        if status == "complete":
            if "sentence" in prompts[idx]:
                require(prompts[idx]["sentence"] == query["sentence"], "Prompt sentence differs")
            prediction = canonical_prediction(query["sentence"], query["prediction"])
            for stage in STAGES:
                prompt = prompts[idx]["prompts"][stage]
                require(isinstance(prompt, str) and bool(prompt.strip()),
                        f"{branch} idx={idx}: missing actual {stage} prompt; rerun inference")
                response = process[idx]["responses"][stage]["content"]
                history.extend([{"role": "user", "content": prompt},
                                {"role": "assistant", "content": response}])
        states[idx] = {"status": status, "error": statuses[idx].get("error"),
                       "prediction": prediction, "history": history}
    metadata = {"path": str(root.resolve()), "run_id": manifest.get("run_id"),
                "prompt_version": compatibility.get("prompt_version"),
                "parser_version": compatibility.get("parser_version")}
    return predictions, states, settings, metadata


def freeze_sources(trf_root: Path, helpfulness_root: Path, limit=None):
    loaded = {branch: _load_source(root, branch) for branch, root in
              (("trf", trf_root), ("helpfulness", helpfulness_root))}
    queries = loaded["trf"][0]
    require(queries.keys() == loaded["helpfulness"][0].keys(), "Source query sets differ")
    records = []
    for idx in sorted(queries):
        sentence = queries[idx]["sentence"]
        require(sentence == loaded["helpfulness"][0][idx]["sentence"],
                f"Source sentences differ idx={idx}")
        branches = {branch: loaded[branch][1][idx] for branch in BRANCHES}
        record = {"idx": idx, "sentence": sentence, "branches": branches,
                  "eligible": all(state["status"] == "complete" for state in branches.values())}
        validate_record(record)
        records.append(record)
    return ({"records": records[:limit] if limit is not None else records},
            {branch: loaded[branch][2] for branch in BRANCHES},
            {branch: loaded[branch][3] for branch in BRANCHES})
