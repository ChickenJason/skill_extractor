"""Standalone TRF reflection inputs and the serial reflection loop for mixed runs."""

from functools import partial

from common.checkpoint_log import CheckpointLog
from common.failed_responses import FailedResponses
from common.inference_conversation import baseline_history
from common.io_utils import indexed, require
from common.qwen_runtime import require_credentials
from common.reflection_checkpoints import commit_stage, publish_groups
from common.reflection_runner import BranchSpec, prepare_reflection, run_reflection
from common.revision_runner import (
    resolve_workspace_settings,
    revision_preview,
    validate_workspace_snapshot,
)
from common.run_contract import baseline_prompts, published_result

from trf_interaction.core import groups, schedule, span_keys
from trf_interaction.reflection import (
    ReflectionState,
    RevisionReflectionState,
    freeze_prompts,
    run_reflection_step,
)

# The mixed runner imports the workspace helpers from this module.
__all__ = [
    "prepare",
    "resolve_workspace_settings",
    "revision_preview",
    "run",
    "run_mixed_reflections",
    "validate_workspace_snapshot",
]


def _source_records(sources, limit, rounds, selected):
    trf_root, manifest = sources["trf"]
    peer_root, peer_manifest = sources.get("helpfulness", (None, None))
    predictions = published_result(trf_root, manifest, "predictions.jsonl")
    statuses = published_result(trf_root, manifest, "statuses.jsonl")
    require(bool(predictions), "Empty TRF source")
    peer_predictions = published_result(peer_root, peer_manifest, "predictions.jsonl") if peer_root else {}
    peer_statuses = published_result(peer_root, peer_manifest, "statuses.jsonl") if peer_root else {}
    records = []
    for idx in sorted(predictions)[:limit]:
        query = predictions[idx]
        sentence = query["sentence"]
        require(isinstance(sentence, str) and sentence.strip(), "Missing target sentence")
        require(idx in statuses, f"Missing TRF source status idx={idx}")
        valid = statuses[idx]["status"] == "complete"
        common_valid, disagrees = False, None
        if peer_root:
            require(idx in peer_predictions and idx in peer_statuses, f"Missing peer record idx={idx}")
            require(peer_predictions[idx]["sentence"] == sentence, f"Peer sentence differs idx={idx}")
            common_valid = valid and peer_statuses[idx]["status"] == "complete"
            if common_valid:
                disagrees = span_keys(query["prediction"]) != span_keys(peer_predictions[idx]["prediction"])
        records.append({"idx": idx, "sentence": sentence, "trf_eligible": valid,
                        "eligible": common_valid, "disagrees": disagrees, "trf_history": [],
                        "trf": {"prediction": query["prediction"]}})
    # Resolve scheduling first. Zero rounds and skipped queries need only baseline outputs.
    active = [r for r in records if rounds and any(schedule(r, g) == "pending" for g in selected)]
    if active:
        process = published_result(trf_root, manifest, "process.jsonl")
        prompts = indexed(baseline_prompts(trf_root, manifest), "TRF prompts")
        for record in active:
            idx = record["idx"]
            require(idx in prompts and idx in process, f"Missing original TRF conversation idx={idx}")
            require(prompts[idx]["sentence"] == record["sentence"], f"TRF prompt sentence differs idx={idx}")
            responses = process[idx]["responses"]
            record["trf_history"] = baseline_history(prompts[idx]["prompts"], responses)
            record["initial_annotation"] = responses["stage1"]["content"]
            record["trf"]["demonstrations"] = [
                {"sentence": demo["sentence"], "trfs": [{"word": t["word"]} for t in demo["trfs"]]}
                for demo in process[idx]["retrieval"]["demonstrations"]
            ]
    freeze_prompts(records, rounds, selected)
    return records


BRANCH = BranchSpec(
    name="trf", label="TRF", groups=partial(groups, "self_reflection"),
    source_records=_source_records, state_cls=ReflectionState, revision_cls=RevisionReflectionState,
    peer="helpfulness",
)


def prepare(args, project_root, preview, saved_manifest=None):
    return prepare_reflection(BRANCH, args, project_root, preview, saved_manifest)


def run_mixed_reflections(root, manifest, groups, client, api_key, progress):
    """Mixed runs execute the reflection groups serially after the evidence groups."""
    log = CheckpointLog(root)
    failures = FailedResponses(root, manifest)

    def compact(*, interrupted):
        # On success the mixed runner first computes the combined final status.
        if interrupted and log.writes:
            publish_groups(root, groups, manifest)

    with log.compact_on_exit(compact):
        for group, states in groups.items():
            for state in states.values():
                while (prompt := state.next_prompt()) is not None:
                    if progress:
                        progress(f"{group} idx={prompt['idx']} round={prompt['round']} {prompt['stage']}")
                    result = run_reflection_step(client, prompt, manifest["settings"]["generation"],
                                                 secrets=[api_key])
                    failures.record(group, prompt, result, round=prompt["round"])
                    commit_stage(log, manifest, group, state, prompt, result)
                    if result["status"] != "complete":
                        break


def run(args, *, project_root, credentials=None, client_factory=None, progress=None, preview=False,
        saved_manifest=None):
    return run_reflection(
        BRANCH, args, project_root=project_root, client_factory=client_factory,
        credentials=credentials if credentials is not None else require_credentials,
        run_step=run_reflection_step, progress=progress, preview=preview, saved_manifest=saved_manifest,
    )

