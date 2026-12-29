"""Reassess Helpfulness evidence and Skill spans from a saved baseline."""

from common.inference_conversation import baseline_history
from common.io_utils import indexed, require
from common.qwen_runtime import require_credentials
from common.reflection_runner import BranchSpec, prepare_reflection, run_reflection
from common.run_contract import baseline_prompts, published_result

from helpfulness_interaction.reflection import (
    GROUP,
    ReflectionState,
    RevisionReflectionState,
    freeze_prompts,
    run_reflection_step,
)


def source_records(source, limit, rounds, manifest):
    predictions = published_result(source, manifest, "predictions.jsonl")
    statuses = published_result(source, manifest, "statuses.jsonl")
    selected = sorted(predictions)[:limit]
    require(bool(selected), "Empty Helpfulness source")
    require(all(idx in statuses for idx in selected), "Missing Helpfulness source statuses")
    needs_history = rounds > 0 and any(statuses[idx]["status"] == "complete" for idx in selected)
    # Zero rounds and skipped queries need no saved conversations or examples.
    prompts = indexed(baseline_prompts(source, manifest), "Helpfulness prompts") if needs_history else {}
    process = published_result(source, manifest, "process.jsonl") if needs_history else {}
    records = []
    for idx in selected:
        query = predictions[idx]
        sentence = query["sentence"]
        require(isinstance(sentence, str) and sentence.strip(), f"Missing target sentence idx={idx}")
        eligible = statuses[idx]["status"] == "complete"
        history, examples = [], []
        if eligible and rounds:
            require(idx in prompts and idx in process, f"Missing original conversation idx={idx}")
            require(prompts[idx]["sentence"] == sentence, f"Helpfulness prompt sentence differs idx={idx}")
            history = baseline_history(prompts[idx]["prompts"], process[idx]["responses"])
            for number, demo in enumerate(process[idx]["retrieval"]["demonstrations"], 1):
                text = demo["sentence"]
                skills = [span["text"] for span in demo["pseudo_annotation"]["spans"]]
                require(isinstance(text, str) and text.strip()
                        and all(isinstance(term, str) and term.strip() for term in skills),
                        f"Missing example sentence or skill text idx={idx} example={number}")
                examples.append({"example_id": number, "sentence": text, "skills": skills})
        record = {"idx": idx, "sentence": sentence, "eligible": eligible,
                  "baseline_prediction": query["prediction"], "history": history, "examples": examples}
        if history:
            record["initial_annotation"] = process[idx]["responses"]["stage1"]["content"]
        freeze_prompts(record, rounds)
        records.append(record)
    return records


def _groups(scope):
    require(scope == "all", "Invalid Helpfulness reflection scope")
    return [GROUP]


def _source_records(sources, limit, rounds, _selected):
    source, manifest = sources["helpfulness"]
    return source_records(source, limit, rounds, manifest)


BRANCH = BranchSpec(
    name="helpfulness", label="Helpfulness", groups=_groups, source_records=_source_records,
    state_cls=ReflectionState, revision_cls=RevisionReflectionState,
)


def prepare(args, project_root, preview, saved_manifest=None):
    root, manifest, groups = prepare_reflection(BRANCH, args, project_root, preview, saved_manifest)
    return root, manifest, groups[GROUP]


def run(args, *, project_root, client_factory=None, progress=None, preview=False, saved_manifest=None):
    return run_reflection(
        BRANCH, args, project_root=project_root, client_factory=client_factory,
        credentials=require_credentials, run_step=run_reflection_step, progress=progress,
        preview=preview, saved_manifest=saved_manifest,
    )
