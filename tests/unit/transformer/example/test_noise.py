from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.tensor import Full, Uniform
from startorch.transformer.example import AdditiveNoise
from startorch.transformer.example.noise import _generate_like

#####################################
#     Tests for _generate_like     #
#####################################


def test_generate_like() -> None:
    values = _generate_like(Full(1), torch.zeros(2, 3, dtype=torch.float64), None)
    assert objects_are_equal(values, torch.ones(2, 3, dtype=torch.float64))


def test_generate_like_rng() -> None:
    values = _generate_like(Uniform(), torch.zeros(4), make_torch_generator(1))
    assert objects_are_equal(values, torch.rand(4, generator=make_torch_generator(1)))


###################################
#     Tests for AdditiveNoise     #
###################################


def test_additive_noise_repr() -> None:
    assert str(AdditiveNoise("x", 1.0)).startswith("AdditiveNoise(")


def test_additive_noise_transform() -> None:
    out = AdditiveNoise("x", 2.0).transform({"x": torch.ones(2, 3)})
    assert objects_are_equal(out, {"x": torch.full((2, 3), 3.0)})


def test_additive_noise_transform_configuration() -> None:
    transformer = AdditiveNoise("x", {"_target_": "startorch.tensor.Full", "value": 1.0})
    assert objects_are_equal(transformer.transform({"x": torch.zeros(2)})["x"], torch.ones(2))


def test_additive_noise_transform_same_seed() -> None:
    transformer = AdditiveNoise("x", Uniform())
    data = {"x": torch.zeros(4)}
    assert objects_are_equal(
        transformer.transform(data, rng=make_torch_generator(1)),
        transformer.transform(data, rng=make_torch_generator(1)),
    )


def test_additive_noise_transform_does_not_change_data() -> None:
    data = {"x": torch.ones(2)}
    AdditiveNoise("x", 1.0).transform(data)
    assert objects_are_equal(data, {"x": torch.ones(2)})


def test_additive_noise_transform_integer_value() -> None:
    with pytest.raises(TypeError, match=r"floating data type"):
        AdditiveNoise("x", 1.0).transform({"x": torch.ones(2, dtype=torch.long)})


def test_additive_noise_transform_missing_key() -> None:
    with pytest.raises(KeyError, match=r"Missing key: x"):
        AdditiveNoise("x", 1.0).transform({})


def test_additive_noise_incorrect_generator() -> None:
    with pytest.raises(TypeError, match=r"TensorGenerator"):
        AdditiveNoise("x", "noise")
