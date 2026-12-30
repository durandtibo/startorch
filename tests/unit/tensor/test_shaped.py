from __future__ import annotations

import pytest

from startorch.tensor import Shaped, Uniform

############################
#     Tests for Shaped     #
############################


@pytest.mark.parametrize(
    ("feature_size", "shape"), [((), (2, 4)), (3, (2, 4, 3)), ((3, 5), (2, 4, 3, 5))]
)
def test_shaped_generate(feature_size: tuple[int, ...], shape: tuple[int, ...]) -> None:
    assert Shaped(Uniform(), feature_size=feature_size).generate((2, 4)).shape == shape
