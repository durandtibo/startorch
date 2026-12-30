from __future__ import annotations

import pytest

from startorch.tensor import Full, Uniform
from startorch.tensor.utils import check_constant_bounds

###########################################
#     Tests for check_constant_bounds     #
###########################################


@pytest.mark.parametrize(
    ("min_value", "max_value"),
    [
        (None, None),
        (Full(1.0), None),
        (None, Full(1.0)),
        (Full(1.0), Full(1.0)),
        (Uniform(2.0, 3.0), Full(1.0)),
    ],
)
def test_check_constant_bounds_valid(min_value: Full | None, max_value: Full | None) -> None:
    check_constant_bounds(min_value, max_value)


def test_check_constant_bounds_invalid() -> None:
    with pytest.raises(ValueError, match=r"`min_value` that is higher than"):
        check_constant_bounds(Full(2.0), Full(1.0))
