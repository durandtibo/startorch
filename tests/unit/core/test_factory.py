from __future__ import annotations

import copy

import pytest
import torch
from coola.equality import objects_are_equal
from coola.utils.imports import module_available

from startorch import Model
from startorch.core import Component, recipe
from startorch.core.factory import _copy
from startorch.laws import Normal

if module_available("numpy"):
    import numpy as np

numpy_available = pytest.mark.skipif(not module_available("numpy"), reason="Requires numpy")


@recipe
def noise(*, std: float = 1.0) -> Model:
    return Model({"value": Normal(std=std)})


@recipe
def shifted(value: torch.Tensor) -> Model:
    return Model({"x": Normal(mean=value)})


@recipe
def wider() -> Model:
    return noise(std=2.0)


@recipe
def broken() -> Model:
    return 1


############################
#     Tests for recipe     #
############################


def test_recipe_repr() -> None:
    assert repr(noise(std=2.0)) == "noise(std=2.0)"


def test_recipe_repr_without_arguments() -> None:
    assert repr(noise()) == "noise()"


def test_recipe_config() -> None:
    assert noise(std=2.0).to_config() == {
        "_target_": f"{__name__}.noise",
        "std": 2.0,
    }


def test_recipe_resolve() -> None:
    assert repr(Component.resolve(noise(std=2.0).to_config())) == "noise(std=2.0)"


def test_recipe_model_values() -> None:
    assert objects_are_equal(
        noise(std=2.0).sample(3, rng=1), Model({"value": Normal(std=2.0)}).sample(3, rng=1)
    )


def test_recipe_copies_tensors() -> None:
    value = torch.tensor(1.0)
    model = shifted(value)
    value.add_(1.0)
    assert model.to_config()["value"]["data"] == 1.0


def test_recipe_of_a_recipe() -> None:
    assert repr(wider()) == "wider()"


def test_recipe_deepcopy() -> None:
    assert repr(copy.deepcopy(noise(std=2.0))) == "noise(std=2.0)"


def test_recipe_keeps_the_name() -> None:
    assert noise.__name__ == "noise"


def test_recipe_annotations_of_the_arguments_are_not_needed() -> None:
    assert noise.__annotations__ == {"return": Model}


def test_recipe_incorrect_argument() -> None:
    with pytest.raises(TypeError, match=r"scale"):
        noise(scale=1.0)


def test_recipe_not_a_model() -> None:
    with pytest.raises(TypeError, match=r"has to return a Model"):
        broken()


###########################
#     Tests for _copy     #
###########################


@pytest.mark.parametrize("value", [1, "a", None, [1, 2], (1, 2), {"a": 1}])
def test_copy(value: object) -> None:
    assert _copy(value) == value


def test_copy_tensor() -> None:
    value = torch.ones(2)
    assert _copy(value) is not value


def test_copy_nested_list() -> None:
    value = [[1]]
    _copy(value)[0].append(2)
    assert value == [[1]]


@numpy_available
def test_copy_numpy_scalar() -> None:
    assert type(_copy(np.float32(0.5))) is float


@numpy_available
def test_copy_numpy_array_in_dict() -> None:
    assert _copy({"a": np.array([1, 2])}) == {"a": [1, 2]}
