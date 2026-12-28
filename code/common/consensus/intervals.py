"""Operations on validated half-open character intervals."""

from fractions import Fraction
from typing import Any


def positive_overlap(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return max(left["start"], right["start"]) < min(
        left["end"], right["end"]
    )


def character_iou(left: dict[str, Any], right: dict[str, Any]) -> tuple[int, int, float]:
    """Return intersection length, union length, and IoU of half-open character intervals."""
    left_start, left_end = left["start"], left["end"]
    right_start, right_end = right["start"], right["end"]
    left_length, right_length = left_end - left_start, right_end - right_start
    if left_length <= 0 or right_length <= 0:
        raise ValueError("IoU spans must have positive character length")
    intersection = max(0, min(left_end, right_end) - max(left_start, right_start))
    union = left_length + right_length - intersection
    return intersection, union, intersection / union


def span_iou(left, right):
    intersection, union, _ = character_iou(left, right)
    return Fraction(intersection, union)


def components(labels, threshold):
    """Connected components of the residual intervals, including isolated nodes."""
    pending = set(range(len(labels)))
    while pending:
        seed = min(pending)
        pending.remove(seed)
        stack, component = [seed], [seed]
        while stack:
            current = labels[stack.pop()]
            neighbors = [i for i in pending if span_iou(current, labels[i]) >= threshold]
            pending.difference_update(neighbors)
            stack.extend(neighbors)
            component.extend(neighbors)
        yield [labels[i] for i in sorted(component)]
