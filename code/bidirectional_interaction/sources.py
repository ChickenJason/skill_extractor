"""Freeze both inference runs without importing either branch's retrieval machinery."""

import math
from pathlib import Path

from common.io_utils import load_json, read_jsonl
from common.run_contract import read_baseline
from bidirectional_interaction.prompts import BRANCHES, STAGES, build_task, canonical_prediction, require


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


def _load_source(root, branch):
    """Read the run once. Only index alignment is global to all samples."""
    manifest = read_baseline(root, branch)
    compatibility = manifest["compatibility"]
    settings = {key: compatibility[key] for key in ("model", "generation")}
    validate_settings(settings)
    predictions = required_jsonl(root, "predictions.jsonl")
    statuses = required_jsonl(root, "statuses.jsonl")
    process = required_jsonl(root, "process.jsonl")
    # Helpfulness's actual Stage 3 prompt includes runtime ratings.
    prompts = (indexed(load_json(root / "prompts/records.json"), "TRF prompt snapshot")
               if branch == "trf" else required_jsonl(root, "prompts.jsonl"))
    require(bool(predictions) and predictions.keys() == statuses.keys() == process.keys() == prompts.keys(),
            f"{branch}: source query sets differ or are empty")
    return {
        "predictions": predictions, "statuses": statuses, "process": process, "prompts": prompts,
        "settings": settings, "provider": manifest["provider"]["resolved"],
        "metadata": {"path": str(root.resolve()), "run_id": manifest.get("run_id"),
                     "parser_version": compatibility.get("parser_version")},
    }


def _freeze_branch(source, branch, idx, sentence):
    status_row = source["statuses"][idx]
    status = status_row.get("status")
    require(status in ("complete", "pending", "request_error", "format_error"),
            f"Unknown {branch} source status idx={idx}")
    result = {"status": status, "error": status_row.get("error"), "prediction": None,
              "prefix": [], "task": ""}
    if status != "complete":
        return result

    require(result["error"] is None, f"Completed {branch} source contains an error idx={idx}")
    prompts = source["prompts"][idx]
    require(prompts.get("sentence", sentence) == sentence, f"Prompt sentence differs idx={idx}")
    result["prediction"] = canonical_prediction(sentence, source["predictions"][idx].get("prediction"))
    responses = source["process"][idx]["responses"]
    for stage in STAGES:
        prompt = prompts["prompts"].get(stage)
        response = responses.get(stage, {}).get("content")
        require(isinstance(prompt, str) and prompt.strip() and isinstance(response, str),
                f"{branch} idx={idx}: missing actual {stage} prompt or response; rerun inference")
        result["prefix"].extend([{"role": "user", "content": prompt},
                                 {"role": "assistant", "content": response}])
    result["task"] = build_task(branch, sentence)
    return result


def freeze_sources(trf_root: Path, helpfulness_root: Path, limit=None):
    loaded = {"trf": _load_source(trf_root, "trf"),
              "helpfulness": _load_source(helpfulness_root, "helpfulness")}
    queries = loaded["trf"]["predictions"]
    peers = loaded["helpfulness"]["predictions"]
    require(queries.keys() == peers.keys(), "Source query sets differ")
    provider = loaded["trf"]["provider"]
    require(provider == loaded["helpfulness"]["provider"],
            "Bidirectional branches must use the same chat provider")
    records = []
    for idx in sorted(queries)[:limit]:
        sentence = queries[idx].get("sentence")
        require(isinstance(sentence, str) and sentence.strip(), f"Invalid sentence idx={idx}")
        require(sentence == peers[idx].get("sentence"), f"Source sentences differ idx={idx}")
        require("<skill>" not in sentence and "</skill>" not in sentence,
                f"Target sentence contains reserved Skill tags idx={idx}")
        branches = {b: _freeze_branch(loaded[b], b, idx, sentence) for b in BRANCHES}
        records.append({"idx": idx, "sentence": sentence, "branches": branches,
                        "eligible": all(state["status"] == "complete" for state in branches.values())})
    return ({"records": records}, {b: loaded[b]["settings"] for b in BRANCHES},
            {b: loaded[b]["metadata"] for b in BRANCHES}, provider)
