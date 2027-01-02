from __future__ import annotations

import copy

import pytest
import torch
from coola.equality import objects_are_equal
from coola.utils.imports import module_available

from startorch import Model
from startorch.core import Component, RecipeInfo, recipe, recipe_info
from startorch.core.factory import _copy, _make_info, _wrap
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


def described(*, std: float = 1.0) -> Model:
    return Model({"value": Normal(std=std)})


def test_recipe_without_description() -> None:
    assert recipe_info(noise) == RecipeInfo()


def test_recipe_with_description() -> None:
    made = recipe(
        difficulty=["std"],
        budget_ms=5.0,
        defaults={"time": 10},
        example={"std": 2.0},
        no_density={"value": "reason"},
    )(described)
    assert recipe_info(made) == RecipeInfo(
        difficulty=("std",),
        budget_ms=5.0,
        defaults={"time": 10},
        example={"std": 2.0},
        no_density={"value": "reason"},
    )


def test_recipe_with_description_records_the_call() -> None:
    assert repr(recipe(difficulty=("std",))(described)(std=2.0)) == "described(std=2.0)"


#################################
#     Tests for recipe_info     #
#################################


def test_recipe_info_of_other_object() -> None:
    assert recipe_info(described) is None


################################
#     Tests for _make_info     #
################################


def make_info(**kwargs: object) -> RecipeInfo:
    arguments = {
        "difficulty": (),
        "budget_ms": None,
        "defaults": None,
        "example": None,
        "no_density": None,
    }
    return _make_info(**(arguments | kwargs))


def test_make_info_empty() -> None:
    assert make_info() == RecipeInfo()


def test_make_info_copies_the_mappings() -> None:
    defaults = {"time": 10}
    info = make_info(defaults=defaults)
    defaults["time"] = 20
    assert info.defaults == {"time": 10}


def test_make_info_difficulty_is_a_string() -> None:
    with pytest.raises(TypeError, match=r"difficulty"):
        make_info(difficulty="std")


@pytest.mark.parametrize("budget_ms", [0.0, -1.0])
def test_make_info_budget_not_positive(budget_ms: float) -> None:
    with pytest.raises(ValueError, match=r"budget_ms"):
        make_info(budget_ms=budget_ms)


def test_make_info_size_lower_than_1() -> None:
    with pytest.raises(ValueError, match=r"defaults\['time'\]"):
        make_info(defaults={"time": 0})


def test_make_info_size_not_an_integer() -> None:
    with pytest.raises(TypeError, match=r"defaults\['time'\]"):
        make_info(defaults={"time": 1.5})


###########################
#     Tests for _wrap     #
###########################


def test_wrap() -> None:
    made = _wrap(described, info=RecipeInfo(difficulty=("std",)))
    assert recipe_info(made) == RecipeInfo(difficulty=("std",))


@pytest.mark.parametrize(
    "info", [RecipeInfo(difficulty=("mean",)), RecipeInfo(example={"mean": 1.0})]
)
def test_wrap_unknown_argument(info: RecipeInfo) -> None:
    with pytest.raises(ValueError, match=r"'described' has no argument 'mean'"):
        _wrap(described, info=info)
