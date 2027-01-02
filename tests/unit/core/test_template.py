from __future__ import annotations

import math
from typing import Any

import pytest
from coola.random import make_torch_generator

from startorch.core import Stream
from startorch.core.template import _ramp_value, _sample_choice, _sample_value, sample_recipe


def sample_many(spec: dict[str, Any]) -> list[Any]:
    rng = make_torch_generator(1)
    return sample_recipe([spec] * 1000, rng=rng)


###################################
#     Tests for sample_recipe     #
###################################


@pytest.mark.parametrize("value", [1, "a", None, {"a": [1, (2,)]}])
def test_sample_recipe_without_random_values(value: Any) -> None:
    assert sample_recipe(value) == value


def test_sample_recipe_nested() -> None:
    spec = {"_sample_": "int", "low": 3, "high": 3}
    assert sample_recipe({"a": [spec, (spec,)]}) == {"a": [3, (3,)]}


def test_sample_recipe_does_not_modify_template() -> None:
    template = {"a": [{"_sample_": "int", "low": 1, "high": 1}]}
    sample_recipe(template)
    assert template == {"a": [{"_sample_": "int", "low": 1, "high": 1}]}


def test_sample_recipe_keeps_order_of_keys() -> None:
    assert list(sample_recipe({"b": 1, "a": 2})) == ["b", "a"]


def test_sample_recipe_order_of_keys_does_not_matter() -> None:
    template = {key: {"_sample_": "uniform", "low": 0.0, "high": 1.0} for key in ("b", "a")}
    assert sample_recipe(template, rng=make_torch_generator(1)) == sample_recipe(
        dict(reversed(template.items())), rng=make_torch_generator(1)
    )


def test_sample_recipe_added_key() -> None:
    spec = {"_sample_": "uniform", "low": 0.0, "high": 1.0}
    first = sample_recipe({"b": spec}, rng=make_torch_generator(1))
    second = sample_recipe({"a": spec, "b": spec}, rng=make_torch_generator(1))
    assert first["b"] == second["b"]


def test_sample_recipe_items_are_independent() -> None:
    spec = {"_sample_": "uniform", "low": 0.0, "high": 1.0}
    first, second = sample_recipe([spec, spec], rng=make_torch_generator(1))
    assert first != second


###################################
#     Tests for _sample_value     #
###################################


def test_sample_value_int() -> None:
    assert set(sample_many({"_sample_": "int", "low": 2, "high": 4})) == {2, 3, 4}


def test_sample_value_uniform() -> None:
    values = sample_many({"_sample_": "uniform", "low": -1.0, "high": 3.0})
    assert -1.0 <= min(values) < -0.9 < 2.9 < max(values) < 3.0


def test_sample_value_log_uniform() -> None:
    values = sample_many({"_sample_": "log_uniform", "low": 0.01, "high": 100.0})
    # half of the values are below the geometric mean
    assert 450 < sum(value < 1.0 for value in values) < 550


def test_sample_value_log_uniform_single_value() -> None:
    value = _sample_value({"_sample_": "log_uniform", "low": 2.0, "high": 2.0}, stream=Stream(1))
    assert math.isclose(value, 2.0)


def test_sample_value_choice() -> None:
    assert set(sample_many({"_sample_": "choice", "values": ["a", "b"]})) == {"a", "b"}


def test_sample_value_choice_nested() -> None:
    spec = {"_sample_": "choice", "values": [{"a": {"_sample_": "int", "low": 1, "high": 1}}]}
    assert _sample_value(spec, stream=Stream(1)) == {"a": 1}


def test_sample_value_unknown_kind() -> None:
    with pytest.raises(ValueError, match=r"Unknown kind of random value: 'normal'"):
        _sample_value({"_sample_": "normal"}, stream=Stream(1))


@pytest.mark.parametrize(
    "spec",
    [
        {"_sample_": "int", "low": 1},
        {"_sample_": "uniform", "low": 1, "high": 2, "step": 1},
        {"_sample_": "choice"},
    ],
)
def test_sample_value_incorrect_keys(spec: dict) -> None:
    with pytest.raises(ValueError, match=r"needs the keys"):
        _sample_value(spec, stream=Stream(1))


@pytest.mark.parametrize("kind", ["int", "uniform", "log_uniform"])
def test_sample_value_empty_range(kind: str) -> None:
    with pytest.raises(ValueError, match=r"lower or equal to `high`"):
        _sample_value({"_sample_": kind, "low": 2, "high": 1}, stream=Stream(1))


def test_sample_value_int_incorrect_bound() -> None:
    with pytest.raises(TypeError, match=r"low"):
        _sample_value({"_sample_": "int", "low": 1.5, "high": 2}, stream=Stream(1))


def test_sample_value_uniform_not_finite() -> None:
    with pytest.raises(ValueError, match=r"high"):
        _sample_value({"_sample_": "uniform", "low": 0.0, "high": math.inf}, stream=Stream(1))


def test_sample_value_log_uniform_not_positive() -> None:
    with pytest.raises(ValueError, match=r"greater than 0"):
        _sample_value({"_sample_": "log_uniform", "low": 0.0, "high": 1.0}, stream=Stream(1))


def test_sample_value_choice_not_a_list() -> None:
    with pytest.raises(TypeError, match=r"list or a tuple"):
        _sample_value({"_sample_": "choice", "values": "ab"}, stream=Stream(1))


def test_sample_value_choice_empty() -> None:
    with pytest.raises(ValueError, match=r"cannot be empty"):
        _sample_value({"_sample_": "choice", "values": []}, stream=Stream(1))


def test_sample_value_uniform_range_overflow() -> None:
    with pytest.raises(ValueError, match=r"high - low must be finite"):
        sample_recipe({"_sample_": "uniform", "low": -1e308, "high": 1e308})


@pytest.mark.parametrize(("level", "expected"), [(0.0, 2), (0.5, 6), (1.0, 10)])
def test_sample_recipe_ramp_int(level: float, expected: int) -> None:
    spec = {"_sample_": "ramp", "low": 2, "high": 10}
    assert sample_recipe(spec, level=level) == expected


def test_sample_recipe_ramp_float_nested() -> None:
    template = {
        "a": [{"_sample_": "choice", "values": [{"_sample_": "ramp", "low": 1.0, "high": 2.0}]}]
    }
    assert sample_recipe(template, rng=1, level=0.25) == {"a": [1.25]}


def test_sample_recipe_ramp_without_level() -> None:
    with pytest.raises(ValueError, match=r"`level` is required"):
        sample_recipe({"_sample_": "ramp", "low": 0, "high": 1})


@pytest.mark.parametrize("level", [-0.1, 1.5])
def test_sample_recipe_incorrect_level(level: float) -> None:
    with pytest.raises(ValueError, match=r"level"):
        sample_recipe({}, level=level)


def test_sample_choice() -> None:
    assert _sample_choice([3], stream=Stream.from_rng(1), level=None) == 3


def test_ramp_value() -> None:
    assert _ramp_value(1.0, 3.0, 0.5) == 2.0
