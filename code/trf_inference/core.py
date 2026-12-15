"""TRF-specific vector matching and three-stage Skill prompts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common.io_utils import load_json
from common.skill_prompts import build_skill_terms_stage1_prompt, TRF_STAGE3_BOUNDARY_GUIDANCE
from demo_retrieval.core import (
    load_embeddings, retrieve as retrieve_examples, load_inputs as load_retrieval_inputs,
)
from demo_retrieval.ranking import cosine
from embedding.embed_trfs import validate_trfs


def load_trf_inputs(paths: dict[str, Path], dimension: int) -> dict[str, Any]:
    words = validate_trfs(load_json(paths["trf_input"]))
    vectors, _ = load_embeddings(
        paths["trf_embeddings"], set(words), name="TRF", dimension=dimension
    )
    return {"trf_words": words, "trf_vectors": vectors}


def load_inputs(paths: dict[str, Path], *, ranking_rule: str = "exact_votes") -> dict[str, Any]:
    inputs = load_retrieval_inputs(paths, ranking_rule=ranking_rule)
    return {**inputs, **load_trf_inputs(paths, inputs["dimension"])}


def attach_trfs(
    evidence: dict[str, Any], inputs: dict[str, Any], *, trf_top_k: int,
) -> dict[str, Any]:
    """Keep pseudo-labels out of TRF evidence without mutating shared retrieval data."""
    trf_rank = {word: rank for rank, word in enumerate(inputs["trf_words"])}
    demonstrations = []
    for demo in evidence["demonstrations"]:
        vector = inputs["demo_vectors"][demo["idx"]]
        trfs = [
            {"word": word, "similarity": cosine(vector, inputs["trf_vectors"][word])}
            for word in inputs["trf_words"]
        ]
        trfs.sort(key=lambda item: (-item["similarity"], trf_rank[item["word"]], item["word"]))
        fields = {key: demo[key] for key in (
            "idx", "sentence", "decision_status", "similarity", "consistency"
        )}
        demonstrations.append({**fields, "trfs": trfs[:trf_top_k]})
    nearest = [
        {key: demo[key] for key in (
            "idx", "sentence", "decision_status", "similarity", "consistency"
        )}
        for demo in evidence["nearest"]
    ]
    return {"nearest": nearest, "demonstrations": demonstrations}


def retrieve(
    query: dict[str, Any], inputs: dict[str, Any], *, neighbors: int, examples: int,
    trf_top_k: int,
) -> dict[str, Any]:
    evidence = retrieve_examples(query, inputs, neighbors=neighbors, examples=examples)
    return attach_trfs(evidence, inputs, trf_top_k=trf_top_k)


def build_prompts(query: dict[str, Any], evidence: dict[str, Any]) -> dict[str, str]:
    sentence = json.dumps(query["sentence"], ensure_ascii=False)
    stage1 = build_skill_terms_stage1_prompt(query["sentence"])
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
    stage3 = TRF_STAGE3_BOUNDARY_GUIDANCE + (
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


def template_material():
    """Render the two example layouts with fixed slots, independent of run data."""
    demo = {"sentence": "<example>", "trfs": [{"word": "<term>"}]}
    return [build_prompts({"sentence": "<target>"}, {"demonstrations": demos})
            for demos in ([], [demo])]
