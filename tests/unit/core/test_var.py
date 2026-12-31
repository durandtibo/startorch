from __future__ import annotations

import pytest

from startorch.core import Var

#########################
#     Tests for Var     #
#########################


def test_var_default() -> None:
    assert Var("float") == Var("float", (), False, None)


def test_var_shape_list() -> None:
    assert Var("float", [2, 3]).shape == (2, 3)


def test_var_categories() -> None:
    assert Var("int", categories=3).categories == 3


@pytest.mark.parametrize("kind", ["double", None])
def test_var_incorrect_kind(kind: object) -> None:
    with pytest.raises(ValueError, match=r"kind"):
        Var(kind)


@pytest.mark.parametrize("shape", [3, "ab"])
def test_var_incorrect_shape_type(shape: object) -> None:
    with pytest.raises(TypeError, match=r"shape"):
        Var("float", shape)


def test_var_negative_dimension() -> None:
    with pytest.raises(ValueError, match=r"non-negative"):
        Var("float", (-1,))


def test_var_incorrect_categories_type() -> None:
    with pytest.raises(TypeError, match=r"categories"):
        Var("int", categories=2.0)


def test_var_zero_categories() -> None:
    with pytest.raises(ValueError, match=r"categories"):
        Var("int", categories=0)


def test_var_categories_of_floats() -> None:
    with pytest.raises(ValueError, match=r"Only integer values have categories"):
        Var("float", categories=2)


def test_var_time() -> None:
    assert Var("float", time=True).time


def test_var_incorrect_time() -> None:
    with pytest.raises(TypeError, match=r"time"):
        Var("float", time=1)
