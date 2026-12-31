from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.compose import Map
from startorch.core import Field, Full
from startorch.example.tabular import SwissRoll
from startorch.op import Abs, Add, Argmax, Div, Exp, MissingValues, SineWave, Sub
from startorch.sequence import Arange
from startorch.tensor import Normal, Shaped

#########################
#     Tests for Map     #
#########################


def test_map_generate() -> None:
    generator = Map(Add(), [Full(1.0), 2.0, 3.0])
    assert objects_are_equal(generator.generate((2,)), torch.tensor([6.0, 6.0]))


def test_map_generate_inputs_in_order() -> None:
    assert objects_are_equal(Map(Sub(), [5.0, 3.0]).generate((2,)), torch.tensor([2.0, 2.0]))


def test_map_generate_promotes_integers() -> None:
    generator = Map(Add(), [Full(1), 0.5])
    assert objects_are_equal(generator.generate((2,)), torch.tensor([1.5, 1.5]))


def test_map_generate_sine_wave() -> None:
    values = Map(SineWave(), [Arange(), 0.25, 0.0, 2.0]).generate((1, 4))
    assert torch.allclose(values, torch.tensor([[0.0, 2.0, 0.0, -2.0]]), atol=1e-6)


def test_map_generate_same_random_seed() -> None:
    generator = Map(Add(), [Normal(), Normal()])
    assert objects_are_equal(
        generator.generate((2, 3), rng=make_torch_generator(1)),
        generator.generate((2, 3), rng=make_torch_generator(1)),
    )


def test_map_generate_independent_inputs() -> None:
    values = Map(Div(), [Normal(), Normal()]).generate((4,), rng=make_torch_generator(1))
    assert not torch.allclose(values, torch.ones(4))


def test_map_generate_changed_shape() -> None:
    with pytest.raises(ValueError, match=r"changed the shape"):
        Map(Argmax(), [1.0]).generate((2, 3))


@pytest.mark.parametrize("size", [(4,), (2, 3), (0,)])
def test_map_generate_feature_shape(size: tuple[int, ...]) -> None:
    generator = Map(Exp(), [Shaped(Full(0.0), 3)])
    assert objects_are_equal(generator.generate(size), torch.ones(*size, 3))


def test_map_generate_different_input_shapes() -> None:
    generator = Map(Add(), [Shaped(Normal(), 3), Shaped(Normal(), 1)])
    with pytest.raises(ValueError, match=r"have to have the same shape"):
        generator.generate((4,))


def test_map_generate_changed_feature_shape() -> None:
    with pytest.raises(ValueError, match=r"changed the shape"):
        Map(Argmax(), [Shaped(Normal(), 3)]).generate((4,))


def test_map_spec_feature_shape() -> None:
    assert Map(Exp(), [Shaped(Normal(), 3)]).spec == Field("float", (3,))


def test_map_spec_different_feature_shapes() -> None:
    assert Map(Add(), [Shaped(Normal(), 3), 1.0]).spec == Field("float", ())


def test_map_configuration() -> None:
    config = Map(Add(), [1.0, 2.0]).to_config()
    assert repr(Map.resolve(config)) == repr(Map(Add(), [1.0, 2.0]))


def test_map_incorrect_number_of_inputs() -> None:
    with pytest.raises(ValueError, match=r"Abs takes 1 input"):
        Map(Abs(), [1.0, 2.0])


def test_map_no_generator() -> None:
    with pytest.raises(ValueError, match=r"generators must not be empty"):
        Map(Add(), [])


def test_map_incorrect_op() -> None:
    with pytest.raises(TypeError, match=r"Op"):
        Map(Normal(), [1.0])


def test_map_batch_generator() -> None:
    with pytest.raises(TypeError, match=r"Expected a generator of tensors"):
        Map(Abs(), [SwissRoll()])


@pytest.mark.parametrize("value", [math.inf, -math.inf])
def test_map_infinite_input(value: float) -> None:
    assert objects_are_equal(Map(Abs(), [value]).generate((1,)), torch.tensor([math.inf]))


def test_map_spec() -> None:
    assert Map(Exp(), [1]).spec == Field("float", ())


def test_map_op_with_several_outputs() -> None:
    with pytest.raises(ValueError, match=r"has to have one output"):
        Map(MissingValues(0.5), [1.0])
