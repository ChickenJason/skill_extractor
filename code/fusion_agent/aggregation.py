"""Align the two published answers without merging or ranking them."""

from common.io_utils import require
from bidirectional_interaction.prompts import BRANCHES


def aligned_records(results):
    """A missing row and a failed row both lack spans but retain distinct statuses."""
    records = []
    for idx in sorted(results["trf"].keys() | results["helpfulness"].keys()):
        present = {b: results[b][idx] for b in BRANCHES if idx in results[b]}
        sentences = {row["sentence"] for row in present.values()}
        require(len(sentences) == 1, f"Source sentences differ idx={idx}")
        records.append({
            "idx": idx,
            "sentence": sentences.pop(),
            "predictions": {b: present[b]["spans"] if b in present else None for b in BRANCHES},
            "source_statuses": {b: present[b]["status"] if b in present else "missing"
                                for b in BRANCHES},
        })
    return records


def has_prediction(record):
    """An empty list is an expert's explicit no-Skill answer."""
    return any(record["predictions"][branch] is not None for branch in BRANCHES)
