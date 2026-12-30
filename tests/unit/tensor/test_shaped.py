from __future__ import annotations

import numpy as np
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


def test_shaped_numpy_integer_feature_size() -> None:
    assert Shaped(Uniform(), feature_size=np.int64(3)).generate((2,)).shape == (2, 3)


@pytest.mark.parametrize("feature_size", [-1, (2, -1)])
def test_shaped_negative_feature_size(feature_size: object) -> None:
    with pytest.raises(ValueError, match=r"`feature_size` dimensions have to be non-negative"):
        Shaped(Uniform(), feature_size=feature_size)


@pytest.mark.parametrize("feature_size", [True, (True,), (2.0,)])
def test_shaped_feature_size_not_integer(feature_size: object) -> None:
    with pytest.raises(TypeError, match=r"`feature_size`"):
        Shaped(Uniform(), feature_size=feature_size)


def test_shaped_feature_size_required() -> None:
    with pytest.raises(TypeError, match=r"feature_size"):
        Shaped(Uniform())
