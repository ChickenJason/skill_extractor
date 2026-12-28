"""Character operations retained from the former matcher."""

import pytest
from common.consensus.intervals import character_iou, positive_overlap


@pytest.mark.parametrize("left,right,expected", [
    ((0, 10), (0, 4), (4, 10, .4)), ((0, 2), (2, 4), (0, 4, 0)),
    ((2, 4), (0, 3), (1, 4, .25)), ((1, 5), (1, 5), (4, 4, 1)),
])
def test_character_intervals(left, right, expected):
    a, b = (dict(start=x, end=y) for x, y in (left, right))
    assert character_iou(a, b) == character_iou(b, a) == expected
    assert positive_overlap(a, b) == bool(expected[0])
