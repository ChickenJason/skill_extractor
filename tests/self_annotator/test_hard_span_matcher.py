"""Character operations retained from the former matcher."""

from fractions import Fraction

import pytest
from common.consensus.intervals import positive_overlap, span_iou


@pytest.mark.parametrize("left,right,expected", [
    ((0, 10), (0, 4), Fraction(4, 10)), ((0, 2), (2, 4), Fraction(0, 4)),
    ((2, 4), (0, 3), Fraction(1, 4)), ((1, 5), (1, 5), Fraction(4, 4)),
])
def test_character_intervals(left, right, expected):
    a, b = (dict(start=x, end=y) for x, y in (left, right))
    assert isinstance(span_iou(a, b), Fraction)
    assert span_iou(a, b) == span_iou(b, a) == expected
    assert positive_overlap(a, b) == bool(expected)
