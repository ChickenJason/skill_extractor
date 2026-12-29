"""Send consensus as user context. Only a real adjudication has a Stage 1 reply."""

from common.failed_responses import format_failure, request_failure
from common.initial_assessment import consensus_answer, initial_status, parse_adjudication, parse_stage1
from common.io_utils import redact_secrets, require, utc_now
from common.qwen_client import expected_request_error
from common.run_contract import STAGES


def _user_prompt(prompts, stage, consensus):
    if stage == "stage2" and consensus:
        return prompts["stage1"] + "\n\n" + prompts[stage]
    return prompts[stage]


def baseline_history(prompts, responses):
    """Reconstruct the actual messages for consumers that continue a baseline chat."""
    require(isinstance(prompts, dict) and isinstance(responses, dict), "Missing baseline conversation")
    consensus = initial_status(responses.get("stage1")) != "unsolved"
    messages = []
    for stage in STAGES:
        prompt, reply = prompts.get(stage), responses.get(stage)
        require(isinstance(prompt, str) and prompt.strip() and isinstance(reply, dict)
                and isinstance(reply.get("content"), str), f"Missing original {stage} prompt or response")
        if stage == "stage1" and consensus:
            continue
        messages.extend([{"role": "user", "content": _user_prompt(prompts, stage, consensus)},
                         {"role": "assistant", "content": reply["content"]}])
    return messages


def run_stages(client, record, generation, *, parse_final, ratings=None,
               secrets=None, on_stage=None, include_audit=True, initial=None):
    prompts = record["prompts"]
    messages = []
    result = {"status": "complete", "prediction": None, "error": None}
    if include_audit:
        responses, parsed = dict.fromkeys(STAGES), dict.fromkeys(STAGES)
        result.update(idx=record["idx"], created_at=utc_now(), responses=responses, parsed=parsed)
        if ratings is not None:
            result["stage3_prompt"] = None

    # Baselines and samples use the same decision and the same chat. Only the log differs.
    if record.get("query_decision", {}).get("status") == "abstained":
        return {**result, "status": "skipped_abstained"}
    answer = consensus_answer(record)
    stages = STAGES if answer is None else STAGES[1:]
    if answer is None:
        require(initial is not None, "Missing Stage 1 adjudicator")
    elif include_audit:
        responses["stage1"] = answer
        parsed["stage1"] = {**parse_stage1(answer["content"]), "validation_status": "valid"}

    def request(max_tokens=None):
        if on_stage is not None:
            on_stage(stage)
        return client.chat(list(messages), temperature=float(generation["temperature"]),
                           max_tokens=int(max_tokens or generation["max_tokens"]))

    for stage in stages:
        prompt = _user_prompt(prompts, stage, answer is not None)
        if stage == "stage3" and include_audit and ratings is not None:
            result["stage3_prompt"] = prompt
        messages.append({"role": "user", "content": prompt})
        try:
            raw = initial(record, request) if stage == "stage1" else request()
        except Exception as error:
            if not expected_request_error(error):
                raise
            if not include_audit:
                return {**request_failure(stage, error, secrets), "prediction": None}
            result.update(status="request_error", error={
                "stage": stage, "type": type(error).__name__,
                "message": redact_secrets(str(error), secrets or []),
                "attempts": getattr(error, "attempts", None),
            })
            return result
        if include_audit:
            responses[stage] = raw
        content = raw.get("content") if isinstance(raw, dict) else None
        try:
            if stage == "stage1":
                decision = parse_adjudication(content, record["sentence"])
                if include_audit:
                    parsed[stage] = {**decision, "validation_status": "valid"}
            elif stage == "stage2" and ratings is not None:
                scores = ratings(content, record["example_id_map"])
                if include_audit:
                    parsed[stage] = scores
            elif stage == "stage3":
                prediction, audit = parse_final(stage, content, record["sentence"])
                if include_audit:
                    parsed[stage] = {**prediction, "reconstruction": audit}
                result["prediction"] = prediction
        except ValueError as error:
            if not include_audit:
                return {**format_failure(stage, error, content, secrets), "prediction": None}
            result.update(status="format_error", error={
                "stage": stage, "type": type(error).__name__,
                "message": redact_secrets(str(error), secrets or []),
            })
            return result
        messages.append({"role": "assistant", "content": content if isinstance(content, str) else ""})
    return result
