"""Freeze both inference runs without importing either branch's retrieval machinery."""

from pathlib import Path

from common.qwen_runtime import validate_settings
from common.io_utils import indexed, require, required_jsonl
from common.run_contract import STAGES, published_result, baseline_prompts, check_published_prompt, read_baseline
from common.skill_spans import canonical_prediction
from bidirectional_interaction.prompts import BRANCHES, build_task


def _load_source(root, branch):
    """Read the run once. Only index alignment is global to all samples."""
    manifest = read_baseline(root, branch)
    compatibility = manifest["compatibility"]
    settings = {key: compatibility[key] for key in ("model", "generation")}
    validate_settings(settings)
    predictions = published_result(root, manifest, "predictions.jsonl")
    statuses = published_result(root, manifest, "statuses.jsonl")
    process = published_result(root, manifest, "process.jsonl")
    # Helpfulness's actual Stage 3 prompt includes runtime ratings.
    prompts = (indexed(baseline_prompts(root, manifest), "TRF prompt snapshot")
               if branch == "trf" else required_jsonl(root, "prompts.jsonl"))
    require(bool(predictions) and predictions.keys() == statuses.keys() == process.keys() == prompts.keys(),
            f"{branch}: source query sets differ or are empty")
    return {
        "predictions": predictions, "statuses": statuses, "process": process, "prompts": prompts,
        "manifest": manifest, "settings": settings, "provider": manifest["provider"]["resolved"],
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
    if branch == "helpfulness":
        check_published_prompt(source["manifest"], idx, prompts["prompts"])
    else:
        require(prompts["sentence"] == sentence, f"Prompt sentence differs idx={idx}")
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
