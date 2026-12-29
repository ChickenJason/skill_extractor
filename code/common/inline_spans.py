"""Pure tag parsing shared by self-annotation and inference."""

from collections.abc import Iterable
from typing import Any

OPEN_TAG = "<skill>"
CLOSE_TAG = "</skill>"


def render_inline_spans(sentence: str, spans: Iterable[dict[str, Any]]) -> str:
    """Insert tags from right to left so validated source offsets stay unchanged."""
    for span in sorted(spans, key=lambda item: (item["start"], item["end"]), reverse=True):
        start, end = span["start"], span["end"]
        sentence = sentence[:start] + OPEN_TAG + sentence[start:end] + CLOSE_TAG + sentence[end:]
    return sentence


def scan_inline_tags(
    annotated_sentence: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Validate tag structure and return payloads in reconstructed-text offsets."""

    reconstructed: list[str] = []
    raw_spans: list[tuple[int, int]] = []
    active_start: int | None = None
    cursor = 0

    while cursor < len(annotated_sentence):
        if annotated_sentence.startswith(OPEN_TAG, cursor):
            if active_start is not None:
                raise ValueError("Skill tags cannot be nested or overlapping")
            active_start = len(reconstructed)
            cursor += len(OPEN_TAG)
            continue
        if annotated_sentence.startswith(CLOSE_TAG, cursor):
            if active_start is None:
                raise ValueError("Closing skill tag has no matching opening tag")
            end = len(reconstructed)
            if end == active_start:
                raise ValueError("Skill tags cannot be empty")
            raw_spans.append((active_start, end))
            active_start = None
            cursor += len(CLOSE_TAG)
            continue
        reconstructed.append(annotated_sentence[cursor])
        cursor += 1

    if active_start is not None:
        raise ValueError("Opening skill tag has no matching closing tag")

    restored_sentence = "".join(reconstructed)
    payloads = [
        {"text": restored_sentence[start:end], "start": start, "end": end}
        for start, end in raw_spans
    ]
    return restored_sentence, payloads


def extract_inline_spans(
    annotated_sentence: str, sentence: str
) -> tuple[str, list[dict[str, Any]]]:
    """Remove inline tags, prove exact reconstruction, and return source offsets."""

    restored_sentence, spans = scan_inline_tags(annotated_sentence)
    if restored_sentence != sentence:
        raise ValueError(
            "Removing skill tags must reconstruct the original sentence exactly"
        )
    return restored_sentence, spans


def _unique_monotonic_payload_assignment(
    sentence: str, payloads: list[str]
) -> list[tuple[int, int]] | None:
    """Return the only ordered non-overlapping exact assignment, otherwise None."""

    solutions: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []

    def search(position: int, minimum_start: int) -> None:
        if len(solutions) > 1:
            return
        if position == len(payloads):
            solutions.append(list(current))
            return
        payload = payloads[position]
        start = sentence.find(payload, minimum_start)
        while start >= 0:
            end = start + len(payload)
            current.append((start, end))
            search(position + 1, end)
            current.pop()
            if len(solutions) > 1:
                return
            start = sentence.find(payload, start + 1)

    search(0, 0)
    return solutions[0] if len(solutions) == 1 else None


def project_tagged_spans(
    tagged_spans: list[dict[str, Any]], sentence: str
) -> list[dict[str, Any]]:
    """Project already scanned payloads without reading the annotated text again."""
    if not tagged_spans:
        raise ValueError("A modified negative response cannot be recovered safely")

    payloads = [span["text"] for span in tagged_spans]
    assignment = _unique_monotonic_payload_assignment(sentence, payloads)
    if assignment is None:
        raise ValueError(
            "Tagged payloads do not have one unique ordered exact mapping in the source sentence"
        )
    return [
        {"text": payload, "start": start, "end": end}
        for payload, (start, end) in zip(payloads, assignment)
    ]


def inline_annotation_text(value: dict[str, Any]) -> str:
    """Validate the single-field response envelope and return its text."""
    if set(value) != {"annotated_sentence"}:
        missing = {"annotated_sentence"} - set(value)
        unexpected = set(value) - {"annotated_sentence"}
        details: list[str] = []
        if missing:
            details.append(f"missing fields: {sorted(missing)}")
        if unexpected:
            details.append(f"unexpected fields: {sorted(unexpected)}")
        raise ValueError("Inline annotation has " + "; ".join(details))

    annotated_sentence = value["annotated_sentence"]
    if not isinstance(annotated_sentence, str):
        raise ValueError("annotated_sentence must be a string")
    return annotated_sentence
