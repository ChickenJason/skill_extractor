"""Backward-compatible exports for the shared demonstration ranking implementation."""

from demo_retrieval.ranking import (  # noqa: F401
    RANKING_RULES,
    RANKING_VERSION,
    cosine,
    load_span_scores,
    rank_examples,
    score_decision,
    score_span_sets,
)
