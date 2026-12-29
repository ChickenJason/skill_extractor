"""Local changes between consecutive skill annotations, in original sentence coordinates."""

from typing import NamedTuple

from common.consensus.samples import canonical_prediction
from common.io_utils import require
from common.run_contract import REVISION_WINDOW


Span = tuple[int, int, str]


class Annotation(NamedTuple):
    number: int
    spans: tuple[Span, ...]


class Change(NamedTuple):
    number: int
    start: int
    end: int
    before: tuple[Span, ...]
    after: tuple[Span, ...]
    returned_to_round: int | None = None


def annotation_snapshot(number, sentence, prediction):
    require(type(number) is int and number >= 0, "Invalid annotation round")
    # canonical_prediction already returns validated spans in sentence order.
    spans = canonical_prediction(sentence, prediction)["spans"]
    return Annotation(number, tuple((s["start"], s["end"], s["text"]) for s in spans))


def _regions(*sides):
    """Sweep connected components of positive overlap. Touching endpoints start a new one."""
    ordered = sorted((span, side) for side, spans in enumerate(sides) for span in spans)
    start = end = None
    for span, side in ordered:
        if end is None or span[0] >= end:
            if end is not None:
                yield start, end, tuple(map(tuple, members))
            start, end = span[:2]
            members = [[] for _ in sides]
        end = max(end, span[1])
        members[side].append(span)
    if end is not None:
        yield start, end, tuple(map(tuple, members))


def compare_annotations(prev, curr):
    require(curr.number == prev.number + 1, "Non-consecutive annotation rounds")
    old, new = set(prev.spans), set(curr.spans)
    return [Change(curr.number, start, end, before, after)
            for start, end, (before, after) in _regions(old - new, new - old)]


def classify_changes(components, round_number):
    """Optional offline labels, kept out of ranking, serialization and model inputs."""
    def classify(old, new):
        if not old or not new:
            return "add" if new else "remove"
        if len(old) == len(new) == 1:
            a, b, _ = old[0]
            c, d, _ = new[0]
            if c <= a and b <= d:
                return "expand"
            if a <= c and d <= b:
                return "shrink"
        elif len(new) == 1:
            return "merge"
        elif len(old) == 1:
            return "split"
        return "replace"

    return [classify(c.before, c.after) for c in components if c.number == round_number]


def detect_reversions(history, changes):
    """Fold both edits in each X -> Y -> X region, leaving independent edits intact."""
    if len(history) < 3:
        return changes
    first, middle, last = history
    returned = []
    covered = set()
    for start, end, (x, y, z) in _regions(first.spans, middle.spans, last.spans):
        if x == z and x != y:
            returned.append(Change(last.number, start, end, y, z, first.number))
            covered.update(x)
            covered.update(y)
    # Each pairwise component belongs to exactly one three-annotation region.
    return returned + [c for c in changes if (c.before or c.after)[0] not in covered]


def _repeated(text, fragment):
    # Advance one code point so that overlapping occurrences are counted too.
    return text.find(fragment, text.index(fragment) + 1) != -1


def serialize_change(sentence, change):
    item = {"round": change.number, "before": [s[2] for s in change.before],
            "after": [s[2] for s in change.after]}
    if change.returned_to_round is not None:
        item["returned_to_round"] = change.returned_to_round
    fragments = item["before"] + item["after"]
    if any(_repeated(sentence, text) for text in fragments):
        item["region"] = [change.start, change.end]
        region = sentence[change.start:change.end]
        if any(_repeated(region, text) for text in fragments):
            item["before_offsets"] = [[a, b] for a, b, _ in change.before]
            item["after_offsets"] = [[a, b] for a, b, _ in change.after]
    return item


def build_revision_memory(sentence, history):
    """Return ordered candidates. Selection also needs the frozen review text."""
    window = tuple(history)[-(REVISION_WINDOW + 1):]
    changes = [change for prev, curr in zip(window, window[1:])
               for change in compare_annotations(prev, curr)]
    if not changes:
        return []
    changes = detect_reversions(window, changes)
    changes.sort(key=lambda c: (c.returned_to_round is None, -c.number, c.start, c.end))
    return [serialize_change(sentence, c) for c in changes]
