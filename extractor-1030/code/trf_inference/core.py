"""Validated inputs, deterministic retrieval, prompts, and three-stage parsing."""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Any

from common.io_utils import load_json, read_jsonl, sha256_file
from embedding.embed_trfs import validate_trfs
from self_annotator.parse_answers import (
    CLOSE_TAG,
    OPEN_TAG,
    recover_exact_tag_payloads,
    scan_inline_tags,
    validate_inline_annotation,
)
from trf_inference.ranking import (
    RANKING_RULES,
    cosine,
    load_span_scores,
    rank_examples,
    score_decision,
)


PROMPT_VERSION = "skill-trf-three-stage-v2-inline"
PARSER_VERSION = "skill-trf-stage3-mojibake-v1"
Vector = tuple[float, ...]

_UNDEFINED_CP1252 = {0x81, 0x8D, 0x8F, 0x90, 0x9D}
_MOJIBAKE_REPLACEMENTS = {
    chr(code): {bytes([code]).decode("cp1252")}
    for code in range(0x80, 0xA0) if code not in _UNDEFINED_CP1252
}
for code in (0x91, 0x92):
    _MOJIBAKE_REPLACEMENTS[chr(code)].add("'")
for code in (0x93, 0x94):
    _MOJIBAKE_REPLACEMENTS[chr(code)].add('"')
for code in (0x96, 0x97):
    _MOJIBAKE_REPLACEMENTS[chr(code)].add("-")


def load_sentences(path: Path) -> list[dict[str, Any]]:
    """Discard every source field except idx and sentence, including gold labels."""

    value = load_json(path)
    if not isinstance(value, list):
        raise TypeError(f"Sentence dataset must be a JSON array: {path}")
    records: list[dict[str, Any]] = []
    seen: set[int] = set()
    for position, item in enumerate(value):
        if not isinstance(item, dict):
            raise TypeError(f"Sentence record {position} must be an object")
        idx, sentence = item.get("idx"), item.get("sentence")
        if type(idx) is not int or idx in seen:
            raise ValueError(f"Sentence record {position} has invalid or duplicate idx: {idx!r}")
        if not isinstance(sentence, str) or not sentence.strip():
            raise ValueError(f"Sentence record {position} needs non-empty sentence")
        seen.add(idx)
        records.append({"idx": idx, "sentence": sentence})
    return sorted(records, key=lambda item: item["idx"])


def _normalize_vector(value: Any, *, name: str, dimension: int | None) -> Vector:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{name} must be a non-empty numeric vector")
    if dimension is not None and len(value) != dimension:
        raise ValueError(f"{name} has dimension {len(value)}, expected {dimension}")
    if any(type(number) not in (int, float) or not math.isfinite(number) for number in value):
        raise ValueError(f"{name} contains a non-finite or non-numeric value")
    numbers = tuple(float(number) for number in value)
    norm = math.sqrt(sum(number * number for number in numbers))
    if not math.isfinite(norm) or norm == 0:
        raise ValueError(f"{name} has zero or non-finite norm")
    return tuple(number / norm for number in numbers)


def load_embeddings(
    path: Path, expected_keys: set[int] | set[str], *, name: str, dimension: int | None = None
) -> tuple[dict[Any, Vector], int]:
    """Load only locally supplied pickle files and require exact key coverage."""

    with path.open("rb") as handle:
        value = pickle.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"{name} embeddings must be a dict")
    key_type = int if all(type(key) is int for key in expected_keys) else str
    if any(type(key) is not key_type for key in value):
        raise ValueError(f"{name} embedding keys have the wrong type")
    if set(value) != expected_keys or len(value) != len(expected_keys):
        missing = sorted(expected_keys - set(value))
        extra = sorted(set(value) - expected_keys, key=str)
        raise ValueError(
            f"{name} embedding keys do not align (missing={missing[:5]}, extra={extra[:5]})"
        )
    normalized: dict[Any, Vector] = {}
    actual_dimension = dimension
    for key in sorted(expected_keys):
        vector = _normalize_vector(value[key], name=f"{name}[{key!r}]", dimension=actual_dimension)
        if actual_dimension is None:
            actual_dimension = len(vector)
        normalized[key] = vector
    if actual_dimension is None:
        raise ValueError(f"{name} embeddings cannot be empty")
    return normalized, actual_dimension


def load_decisions(
    path: Path, demos: list[dict[str, Any]], source_sha256: str
) -> dict[int, dict[str, Any]]:
    sentences = {item["idx"]: item["sentence"] for item in demos}
    decisions: dict[int, dict[str, Any]] = {}
    for item in read_jsonl(path):
        idx = item.get("idx")
        if type(idx) is not int or idx not in sentences or idx in decisions:
            raise ValueError(f"Decision has unknown or duplicate idx: {idx!r}")
        if item.get("sentence") != sentences[idx] or item.get("source_sha256") != source_sha256:
            raise ValueError(f"Decision idx={idx} does not match example source")
        status = item.get("status")
        if status not in {"accepted", "negative", "unsolved", "abstained"}:
            raise ValueError(f"Decision idx={idx} has unknown status {status!r}")
        if status in {"accepted", "negative"}:
            expected = 1 if status == "accepted" else 0
            if item.get("has_skill") != expected:
                raise ValueError(f"Decision idx={idx} status and has_skill disagree")
            decisions[idx] = {
                "status": status, "score_source": score_decision(item), "raw_decision": item,
            }
        else:
            decisions[idx] = {"status": status, "raw_decision": item}
    if set(decisions) != set(sentences):
        raise ValueError("Decisions do not cover every example idx")
    return decisions


def load_inputs(paths: dict[str, Path], *, ranking_rule: str = "exact_votes") -> dict[str, Any]:
    if ranking_rule not in RANKING_RULES:
        raise ValueError(f"Unknown ranking rule: {ranking_rule}")
    demos = load_sentences(paths["demo_input"])
    queries = load_sentences(paths["query_input"])
    if not demos or not queries:
        raise ValueError("Example and query datasets must be non-empty")
    for query in queries:
        if OPEN_TAG in query["sentence"] or CLOSE_TAG in query["sentence"]:
            raise ValueError(
                f"Query idx={query['idx']} contains a reserved Skill tag in its source sentence"
            )
    decisions = load_decisions(paths["decisions"], demos, sha256_file(paths["demo_input"]))
    if ranking_rule != "exact_votes":
        if "uncertainty_audit" not in paths:
            raise ValueError(f"Ranking rule {ranking_rule} requires an uncertainty audit")
        scores = load_span_scores(
            paths["uncertainty_audit"],
            {idx: item["raw_decision"] for idx, item in decisions.items()},
            ranking_rule,
        )
        for idx, score in scores.items():
            decisions[idx]["score_source"] = score
    demo_vectors, dimension = load_embeddings(
        paths["demo_embeddings"], {item["idx"] for item in demos}, name="example"
    )
    query_vectors, _ = load_embeddings(
        paths["query_embeddings"], {item["idx"] for item in queries},
        name="query", dimension=dimension,
    )
    words = validate_trfs(load_json(paths["trf_input"]))
    trf_vectors, _ = load_embeddings(
        paths["trf_embeddings"], set(words), name="TRF", dimension=dimension
    )
    eligible = [
        {**item, "status": decisions[item["idx"]]["status"],
         "score_source": decisions[item["idx"]]["score_source"]}
        for item in demos
        if decisions[item["idx"]]["status"] in {"accepted", "negative"}
    ]
    same_dataset = demos == queries
    return {
        "demos": eligible,
        "queries": queries,
        "demo_vectors": demo_vectors,
        "query_vectors": query_vectors,
        "trf_vectors": trf_vectors,
        "trf_words": words,
        "same_dataset": same_dataset,
        "dimension": dimension,
    }


def retrieve(
    query: dict[str, Any], inputs: dict[str, Any], *, neighbors: int, examples: int,
    trf_top_k: int,
) -> dict[str, Any]:
    nearest, selected = rank_examples(query, inputs, neighbors=neighbors, examples=examples)
    trf_rank = {word: rank for rank, word in enumerate(inputs["trf_words"])}
    demonstrations = []
    for demo in selected:
        vector = inputs["demo_vectors"][demo["idx"]]
        trfs = [
            {"word": word, "similarity": cosine(vector, inputs["trf_vectors"][word])}
            for word in inputs["trf_words"]
        ]
        trfs.sort(key=lambda item: (-item["similarity"], trf_rank[item["word"]], item["word"]))
        demonstrations.append({**demo, "trfs": trfs[:trf_top_k]})
    return {"nearest": nearest, "demonstrations": demonstrations}


def build_prompts(query: dict[str, Any], evidence: dict[str, Any]) -> dict[str, str]:
    sentence = json.dumps(query["sentence"], ensure_ascii=False)
    stage1 = (
        "Task: identify possible Skill terms in the target sentence. Skill is the only label. "
        "List each possible skill term, or represent None with has_skill=false and skills=[]. "
        "Return only a JSON object with boolean has_skill and string-list skills. "
        "If has_skill=true, skills must be nonempty.\n"
        f"Target sentence: {sentence}"
    )
    examples = "\n".join(
        f"Example {position}: {json.dumps(demo['sentence'], ensure_ascii=False)}\n"
        f"TRFs: {json.dumps([item['word'] for item in demo['trfs']], ensure_ascii=False)}"
        for position, demo in enumerate(evidence["demonstrations"], start=1)
    )
    stage2 = (
        "TRFs are corpus-level terms related to Skill extraction. Based on the example "
        "sentences and their vector-matched TRFs, infer relevant TRFs for the target sentence. "
        "These TRFs are retrieval cues, not verified Skill spans or ground-truth annotations. "
        "Return only a JSON object: {\"trfs\": [\"term\", ...]}. An empty list is allowed.\n"
        f"Target sentence: {sentence}\n"
        f"{examples if examples else 'No examples are available.'}"
    )
    stage3 = (
        "Using the earlier Skill-term assessment and inferred TRFs, mark only Skill "
        "spans in the target sentence. Copy the target sentence character for character "
        "and only insert <skill> immediately before each Skill span and </skill> "
        "immediately after it. Preserve every space, punctuation mark, letter case, "
        "and other character exactly; do not rewrite or infer text. Tags must be "
        "balanced and cannot be empty, nested, overlapping, or redundant. "
        "If there is no Skill, copy the entire sentence unchanged. "
        "Before answering, remove the tags mentally and confirm the result is "
        "identical to the target sentence. Return only a JSON object with exactly "
        "one field, annotated_sentence, and no explanation. "
        "Positive example: {\"annotated_sentence\":\"Use <skill>SQL</skill> .\"}. "
        "Negative example: {\"annotated_sentence\":\"No explicit skill .\"}.\n"
        f"Target sentence: {sentence}"
    )
    return {"stage1": stage1, "stage2": stage2, "stage3": stage3}


def _allowed_mojibake_repairs(source: str, reconstructed: str) -> list[dict[str, Any]]:
    if len(source) != len(reconstructed):
        raise ValueError("Stage 3 reconstruction has an insertion or deletion")
    replacements = []
    for offset, (original, model) in enumerate(zip(source, reconstructed)):
        if original == model:
            continue
        if model not in _MOJIBAKE_REPLACEMENTS.get(original, ()):
            raise ValueError(f"Stage 3 changed non-mojibake text at offset {offset}")
        replacements.append({"offset": offset, "source": original, "model": model})
    return replacements


def parse_response_with_reconstruction(
    stage: str, content: str, sentence: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if stage != "stage3":
        raise ValueError(f"Unknown stage: {stage}")
    try:
        value = json.loads(content)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"{stage} is not a JSON object: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{stage} must be a JSON object")
    try:
        spans = validate_inline_annotation(value, sentence)["spans"]
        reconstruction = {"status": "exact", "replacements": []}
    except ValueError as error:
        if str(error) != "Removing skill tags must reconstruct the original sentence exactly":
            raise
        # Handle cases where the source contains mojibake and the LLM silently repairs it.
        reconstructed, tagged_spans = scan_inline_tags(value["annotated_sentence"])
        replacements = _allowed_mojibake_repairs(sentence, reconstructed)
        if any(sentence[span["start"]:span["end"]] != span["text"] for span in tagged_spans):
            raise ValueError("Stage 3 changed text inside a Skill tag") from error
        spans, _ = recover_exact_tag_payloads(value["annotated_sentence"], sentence)
        reconstruction = {"status": "projected", "replacements": replacements}
    if any(not span["text"].strip() for span in spans):
        raise ValueError("stage3 Skill tags cannot contain only whitespace")
    return {"has_skill": bool(spans), "spans": spans}, reconstruction


def parse_response(stage: str, content: str, sentence: str) -> dict[str, Any]:
    prediction, _ = parse_response_with_reconstruction(stage, content, sentence)
    return prediction
