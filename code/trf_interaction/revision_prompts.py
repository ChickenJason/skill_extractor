"""Compatibility imports for the TRF revision prompt API."""

from common.revision_prompts import (
    freeze_revision_pack, render_review_focus, render_round, select_changes,
    validate_revision_pack, validate_task_layout,
)

__all__ = [
    "freeze_revision_pack", "render_review_focus", "render_round", "select_changes",
    "validate_revision_pack", "validate_task_layout",
]
