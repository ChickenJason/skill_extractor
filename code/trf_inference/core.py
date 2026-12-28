"""TRF-specific vector matching and three-stage Skill prompts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common.io_utils import load_json, sha256_file, sha256_json
from common.prompt_templates import render_template
from common.skill_prompts import (
    NO_EXAMPLES, TRF_EXAMPLE_GUIDANCE, TRF_STAGE2_SELECTION, TRF_STAGE3_BOUNDARY_GUIDANCE,
    build_skill_terms_stage1_prompt,
)
from demo_retrieval.core import load_embeddings
from demo_retrieval.ranking import cosine
from embedding.embed_trfs import validate_trfs, verify_vectors


def load_trf_inputs(paths: dict[str, Path], dimension: int) -> dict[str, Any]:
    value = load_json(paths["trf_input"])
    words = validate_trfs(value)
    metadata = verify_vectors(paths["trf_embeddings"], words, dimension)
    vectors, _ = load_embeddings(
        paths["trf_embeddings"], set(words), name="TRF", dimension=dimension
    )
    return {"trf_words": words, "trf_vectors": vectors, "trf_origin": {
        "trf_sha256": sha256_file(paths["trf_input"]), "annotation": value["annotation"],
        "metadata_sha256": sha256_json(metadata), "vectors_sha256": metadata["vectors_sha256"],
    }}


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


def build_prompts(query: dict[str, Any], evidence: dict[str, Any]) -> dict[str, str]:
    sentence = json.dumps(query["sentence"], ensure_ascii=False)
    stage1 = build_skill_terms_stage1_prompt(query["sentence"])
    examples = "\n".join(
        render_template(
            __file__, "stage2_example", number=position,
            sentence_json=json.dumps(demo["sentence"], ensure_ascii=False),
            trfs_json=json.dumps([item["word"] for item in demo["trfs"]], ensure_ascii=False),
        )
        for position, demo in enumerate(evidence["demonstrations"], start=1)
    )
    stage2 = render_template(
        __file__, "stage2", example_guidance=TRF_EXAMPLE_GUIDANCE,
        selection=TRF_STAGE2_SELECTION, sentence_json=sentence, examples=examples or NO_EXAMPLES,
    )
    stage3 = render_template(
        __file__, "stage3", boundary_guidance=TRF_STAGE3_BOUNDARY_GUIDANCE, sentence_json=sentence,
    )
    return {"stage1": stage1, "stage2": stage2, "stage3": stage3}
