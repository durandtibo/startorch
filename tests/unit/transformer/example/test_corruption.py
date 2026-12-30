from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator
from typing_extensions import override

from startorch.transformer.example import MissingValues
from startorch.transformer.example.corruption import (
    _Corruption,
    _sample_uniform,
    _validate_floating,
    _validate_rate,
)


class _Double(_Corruption):
    @override
    def _corrupt(
        self, value: torch.Tensor, *, rng: torch.Generator | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return value * 2, value if self._extra_key is not None else None


#################################
#     Tests for _Corruption     #
#################################


def test_corruption_transform() -> None:
    data = {"a": torch.ones(2), "b": torch.zeros(2)}
    out = _Double("a", extra_key="c", exist_ok=False).transform(data)
    assert objects_are_equal(
        out, {"a": torch.full((2,), 2.0), "b": torch.zeros(2), "c": torch.ones(2)}
    )


def test_corruption_transform_without_extra_key() -> None:
    out = _Double("a", extra_key=None, exist_ok=False).transform({"a": torch.ones(2)})
    assert objects_are_equal(out, {"a": torch.full((2,), 2.0)})


def test_corruption_transform_does_not_change_data() -> None:
    data = {"a": torch.ones(2)}
    _Double("a", extra_key="c", exist_ok=False).transform(data)
    assert objects_are_equal(data, {"a": torch.ones(2)})


def test_corruption_transform_missing_key() -> None:
    with pytest.raises(KeyError, match=r"Missing key: a"):
        _Double("a", extra_key=None, exist_ok=False).transform({})


def test_corruption_transform_existing_extra_key() -> None:
    transformer = _Double("a", extra_key="b", exist_ok=False)
    with pytest.raises(KeyError, match=r"Key b already exists"):
        transformer.transform({"a": torch.ones(2), "b": torch.ones(2)})


def test_corruption_transform_exist_ok() -> None:
    out = _Double("a", extra_key="b", exist_ok=True).transform(
        {"a": torch.ones(2), "b": torch.zeros(2)}
    )
    assert objects_are_equal(out["b"], torch.ones(2))


def test_corruption_incorrect_exist_ok() -> None:
    with pytest.raises(TypeError, match=r"exist_ok must be"):
        _Double("a", extra_key=None, exist_ok=1)


def test_corruption_extra_key_equal_to_key() -> None:
    with pytest.raises(ValueError, match=r"has to differ"):
        _Double("a", extra_key="a", exist_ok=True)


####################################
#     Tests for _validate_rate     #
####################################


@pytest.mark.parametrize("rate", [0, 0.5, 1.0])
def test_validate_rate(rate: float) -> None:
    assert _validate_rate(rate) == float(rate)


@pytest.mark.parametrize("rate", [-0.1, 1.1, math.nan])
def test_validate_rate_incorrect_value(rate: float) -> None:
    with pytest.raises(ValueError, match=r"rate"):
        _validate_rate(rate)


def test_validate_rate_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"rate"):
        _validate_rate("0.5")


########################################
#     Tests for _validate_floating     #
########################################


def test_validate_floating() -> None:
    _validate_floating(torch.ones(2), "a")


def test_validate_floating_incorrect() -> None:
    with pytest.raises(TypeError, match=r"'a' has to have a floating data type"):
        _validate_floating(torch.ones(2, dtype=torch.long), "a")


#####################################
#     Tests for _sample_uniform     #
#####################################


def test_sample_uniform() -> None:
    values = _sample_uniform((2, 3), torch.ones(1), make_torch_generator(1))
    assert objects_are_equal(values, torch.rand(2, 3, generator=make_torch_generator(1)))


def test_sample_uniform_global_rng() -> None:
    torch.manual_seed(1)
    values = _sample_uniform((3,), torch.ones(1), None)
    torch.manual_seed(1)
    assert objects_are_equal(values, torch.rand(3))


###################################
#     Tests for MissingValues     #
###################################


def test_missing_values_repr() -> None:
    assert str(MissingValues("x", 0.1)).startswith("MissingValues(")


def test_missing_values_transform_all_missing() -> None:
    out = MissingValues("x", rate=1.0).transform({"x": torch.ones(2, 3)})
    assert objects_are_equal(out["x_missing"], torch.ones(2, 3, dtype=torch.bool))


def test_missing_values_transform_none_missing() -> None:
    out = MissingValues("x", rate=0.0).transform({"x": torch.ones(2, 3)})
    assert objects_are_equal(
        out, {"x": torch.ones(2, 3), "x_missing": torch.zeros(2, 3, dtype=torch.bool)}
    )


def test_missing_values_transform_mask_matches_nan() -> None:
    out = MissingValues("x", rate=0.5).transform(
        {"x": torch.ones(10, 4)}, rng=make_torch_generator(1)
    )
    assert objects_are_equal(out["x"].isnan(), out["x_missing"])


def test_missing_values_transform_rate() -> None:
    out = MissingValues("x", rate=0.3).transform(
        {"x": torch.ones(10000)}, rng=make_torch_generator(1)
    )
    assert out["x_missing"].float().mean().item() == pytest.approx(0.3, abs=0.02)


def test_missing_values_transform_mask_key() -> None:
    out = MissingValues("x", rate=0.0, mask_key="m").transform({"x": torch.ones(2)})
    assert list(out) == ["x", "m"]


def test_missing_values_transform_does_not_change_data() -> None:
    data = {"x": torch.ones(2)}
    MissingValues("x", rate=1.0).transform(data)
    assert objects_are_equal(data, {"x": torch.ones(2)})


def test_missing_values_transform_integer_value() -> None:
    with pytest.raises(TypeError, match=r"floating data type"):
        MissingValues("x", rate=0.1).transform({"x": torch.ones(2, dtype=torch.long)})


def test_missing_values_incorrect_rate() -> None:
    with pytest.raises(ValueError, match=r"rate"):
        MissingValues("x", rate=2.0)
