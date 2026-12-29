"""Compatibility imports for the TRF revision API."""

from common.revision_memory import (
    Annotation, Change, Span, annotation_snapshot, build_revision_memory, classify_changes,
    compare_annotations, detect_reversions, serialize_change,
)

__all__ = [
    "Annotation", "Change", "Span", "annotation_snapshot", "build_revision_memory",
    "classify_changes", "compare_annotations", "detect_reversions", "serialize_change",
]
