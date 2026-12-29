"""Share a single evidence-based adjudication for unresolved baseline targets."""

from contextlib import contextmanager
import errno
import json
import os
from time import sleep
from typing import Any

from common.io_utils import atomic_write_json, load_json, require, sha256_json
from common.prompt_templates import render_template


def _decision(record):
    # Fusion can read published sampling results without the retrieval package.
    from demo_retrieval.core import validate_query_decision
    return validate_query_decision(record, record.get("query_decision"))


def parse_stage1(content: Any) -> dict[str, Any]:
    try:
        value = json.loads(content)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"stage1 is not a JSON object: {error}") from error
    if not isinstance(value, dict) or set(value) != {"has_skill", "skills"}:
        raise ValueError("stage1 must have exactly has_skill and skills")
    has_skill, skills = value["has_skill"], value["skills"]
    if (type(has_skill) is not bool or not isinstance(skills, list)
            or any(not isinstance(word, str) or not word.strip() for word in skills)
            or has_skill != bool(skills)):
        raise ValueError("stage1 has inconsistent has_skill or skills")
    return {"has_skill": has_skill, "skills": skills}


def parse_adjudication(content, sentence):
    value = parse_stage1(content)
    offset = 0
    for skill in value["skills"]:
        start = sentence.find(skill, offset)
        require(start >= 0, "Adjudicated Skills must occur verbatim in sentence order")
        offset = start + len(skill)
    return value


def consensus_answer(record):
    return _consensus_answer(_decision(record))


def _consensus_answer(decision):
    status = decision["status"]
    require(status != "abstained", "An abstained target must be skipped before inference")
    if status == "unsolved":
        return None
    terms = [span["text"] for span in decision["spans"]]
    return {"source": "self_annotation", "decision_status": status,
            "content": json.dumps({"has_skill": bool(terms), "skills": terms}, ensure_ascii=False)}


def _sample_lines(decision):
    return "\n".join(
        f"Sample {i}: " + ("unavailable" if item is None else json.dumps(item, ensure_ascii=False))
        for i, item in enumerate(decision["samples"], 1)
    )


def build_initial_prompt(record):
    decision = _decision(record)
    if decision["status"] == "abstained":
        return "Skipped: awaiting five valid self-annotation results."
    sentence = json.dumps(record["sentence"], ensure_ascii=False)
    answer = _consensus_answer(decision)
    if answer is not None:
        return render_template(__file__, "stage1", sentence_json=sentence, annotation_json=answer["content"])
    guidance = ("The votes support the presence of Skills. Focus on which spans to retain."
                if decision["existence_positive"] else
                "The votes do not settle whether any Skill is present. Decide this from the target.")
    return render_template(__file__, "adjudicate_stage1", sentence_json=sentence,
                           samples=_sample_lines(decision), existence_guidance=guidance)


def validate_initial_evidence(record):
    """Allow frozen instructions, but never resume with another sentence or a substituted vote."""
    decision = _decision(record)
    if decision["status"] == "abstained":
        return
    text = record["prompts"]["stage1"]
    answer = _consensus_answer(decision)
    evidence = ("Preliminary annotation: " + answer["content"] if answer is not None
                else _sample_lines(decision))
    target = "Target sentence: " + json.dumps(record["sentence"], ensure_ascii=False)
    require(target in text.split("\n") and f"\n{evidence}\n" in f"\n{text}\n",
            f"Frozen Stage 1 evidence differs idx={record['idx']}")


def initial_status(answer):
    """Reject unmarked blind replies before reconstructing a conversation."""
    require(isinstance(answer, dict), "Missing Stage 1 response")
    source, status = answer.get("source"), answer.get("decision_status")
    require((source == "self_annotation" and status in ("accepted", "negative"))
            or (source in ("adjudication", "shared_adjudication") and status == "unsolved"),
            "Invalid Stage 1 source or decision_status. Rebuild the baseline.")
    return status


def validate_initial_response(record, attempt):
    """Check replay against the frozen decision, including a failed adjudication."""
    expected = consensus_answer(record)
    raw, parsed = attempt["responses"]["stage1"], attempt["parsed"]["stage1"]
    if expected is not None:
        require(raw == expected, "Stage 1 differs from self-annotation")
    elif raw is not None:
        require(initial_status(raw) == "unsolved",
                "Invalid Stage 1 adjudication source")
    if isinstance(attempt["error"], dict) and attempt["error"].get("stage") == "stage1":
        require(expected is None and parsed is None
                and (raw is None) == (attempt["status"] == "request_error")
                and (raw is None or raw["source"] == "adjudication")
                and all(attempt[k][s] is None for k in ("responses", "parsed")
                        for s in ("stage2", "stage3")), "Invalid failed Stage 1 adjudication")
        return
    require(isinstance(raw, dict) and sha256_json(parsed) == sha256_json(
                {**parse_adjudication(raw["content"], record["sentence"]), "validation_status": "valid"}),
            "Invalid Stage 1 response")


@contextmanager
def _exclusive(path):
    """Lock a separate file so atomic replacement of the answer is safe on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            while True:
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    sleep(0.1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield  # Closing the handle releases the lock, also on interruption.


class SharedAdjudication:
    """Single writer per query, independent of branch, retrieval ranking and run order."""

    def __init__(self, directory, manifest, latest):
        settings = manifest["settings"]
        self.directory = directory
        self.max_tokens = settings["stage1_max_tokens"]
        self.scope = sha256_json([
            "skill-adjudication-v1",
            manifest["provider"]["resolved"], manifest["provider"].get("base_url"),
            settings["model"], self.max_tokens, settings["generation"]["temperature"],
        ])
        self.origin = settings["upstream"]["query_annotation"]
        self.previous = {idx: row["responses"]["stage1"]["content"] for idx, row in latest.items()
                         if row["status"] != "complete" and row["parsed"]["stage1"] is not None}

    def __call__(self, record, request):
        idx, status = record["idx"], record["query_decision"]["status"]
        require(status == "unsolved", "Only unsolved queries need adjudication")
        origin = record.get("updated_annotation", self.origin)
        key = sha256_json([self.scope, origin["dataset_id"], origin["run_id"], idx,
                           record["sentence"], record["query_decision"], record["prompts"]["stage1"]])
        path = self.directory / f"{key}.json"
        previous = self.previous.get(idx)
        with _exclusive(path.with_suffix(".lock")):
            if path.exists():
                item = load_json(path)
                require(isinstance(item, dict) and isinstance(item.get("content"), str),
                        f"Invalid shared Stage 1 answer for idx={idx}")
                content = item["content"]
                require(item.get("digest") == sha256_json([key, content])
                        and (previous is None or previous == content),
                        f"Shared Stage 1 answer differs for idx={idx}")
                parse_adjudication(content, record["sentence"])
            else:
                if previous is None:
                    raw = {**request(self.max_tokens), "source": "adjudication", "decision_status": status}
                    content = raw.get("content")
                    try:
                        parse_adjudication(content, record["sentence"])
                    except ValueError:
                        return raw  # Log the failed attempt. Never share an invalid answer.
                else:
                    content = previous
                atomic_write_json(path, {"content": content, "digest": sha256_json([key, content])})
                if previous is None:
                    return raw
            return {"source": "shared_adjudication", "decision_status": status, "content": content}
