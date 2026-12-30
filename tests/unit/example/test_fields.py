from __future__ import annotations

import numpy as np
import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.example import Fields
from startorch.example.fields import _to_shape, _validate_feature_size
from startorch.tensor import Uniform

############################
#     Tests for Fields     #
############################


def test_fields_generate() -> None:
    batch = Fields({"a": 1.0, "b": 2}).generate((2,))
    assert objects_are_equal(batch, {"a": torch.ones(2), "b": torch.full((2,), 2)})


def test_fields_generate_shared_feature_size() -> None:
    batch = Fields({"a": 1.0}, feature_size=(3,)).generate((2, 4))
    assert batch["a"].shape == (2, 4, 3)


def test_fields_generate_mapping_feature_size() -> None:
    batch = Fields({"a": 1.0, "b": 1.0}, feature_size={"a": (3,)}).generate((2,))
    assert {key: tuple(value.shape) for key, value in batch.items()} == {"a": (2, 3), "b": (2,)}


@pytest.mark.parametrize("seed", [1, 2])
def test_fields_generate_same_random_seed(seed: int) -> None:
    generator = Fields({"a": Uniform()})
    assert objects_are_equal(
        generator.generate((4,), rng=make_torch_generator(seed)),
        generator.generate((4,), rng=make_torch_generator(seed)),
    )


def test_fields_no_generator() -> None:
    with pytest.raises(ValueError, match=r"generators must not be empty"):
        Fields({})


def test_fields_unknown_feature_size_key() -> None:
    with pytest.raises(ValueError, match=r"Unknown keys in feature_size: \['typo'\]"):
        Fields({"a": 1.0}, feature_size={"typo": (3,)})


def test_fields_generate_integer_feature_size() -> None:
    assert Fields({"a": 1.0}, feature_size=3).generate((2,))["a"].shape == (2, 3)


def test_fields_generate_integer_feature_size_mapping() -> None:
    assert Fields({"a": 1.0}, feature_size={"a": 3}).generate((2,))["a"].shape == (2, 3)


@pytest.mark.parametrize("feature_size", [-1, (2, -1), {"a": -1}])
def test_fields_negative_feature_size(feature_size: object) -> None:
    with pytest.raises(ValueError, match=r"`feature_size` dimensions have to be non-negative"):
        Fields({"a": 1.0}, feature_size=feature_size)


@pytest.mark.parametrize("feature_size", [True, (True,), {"a": (2.0,)}])
def test_fields_feature_size_not_integer(feature_size: object) -> None:
    with pytest.raises(TypeError, match=r"`feature_size`"):
        Fields({"a": 1.0}, feature_size=feature_size)


###############################
#     Tests for _to_shape     #
###############################


@pytest.mark.parametrize(
    ("feature_size", "shape"), [((), ()), (3, (3,)), (np.int64(3), (3,)), ([3, 5], (3, 5))]
)
def test_to_shape(feature_size: object, shape: tuple[int, ...]) -> None:
    assert _to_shape(feature_size) == shape


def test_to_shape_negative() -> None:
    with pytest.raises(ValueError, match=r"non-negative"):
        _to_shape(-1)


def test_to_shape_not_integer() -> None:
    with pytest.raises(TypeError, match=r"have to be integers"):
        _to_shape((2.0,))


############################################
#     Tests for _validate_feature_size     #
############################################


@pytest.mark.parametrize("feature_size", [3, (3,), {}, {"a": 3}])
def test_validate_feature_size_valid(feature_size: object) -> None:
    _validate_feature_size(feature_size, {"a": None})


def test_validate_feature_size_unknown_keys() -> None:
    with pytest.raises(ValueError, match=r"Unknown keys in feature_size: \['b', 'c'\]"):
        _validate_feature_size({"c": 1, "b": 2}, {"a": None})


def test_fields_feature_size_does_not_share_data() -> None:
    feature_size = {"a": [2]}
    generator = Fields({"a": 1.0}, feature_size=feature_size)
    feature_size["a"].append(3)
    assert generator.generate((1,))["a"].shape == (1, 2)
