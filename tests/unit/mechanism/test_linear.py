from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.mechanism import MLP, Linear
from startorch.mechanism.linear import _prepare_inputs, _sample_weights, _validate_dimension

#########################################
#     Tests for _validate_dimension     #
#########################################


def test_validate_dimension() -> None:
    assert _validate_dimension(3, "in_size") == 3


def test_validate_dimension_incorrect_value() -> None:
    with pytest.raises(ValueError, match=r"in_size"):
        _validate_dimension(0, "in_size")


def test_validate_dimension_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"in_size"):
        _validate_dimension(1.5, "in_size")


#####################################
#     Tests for _sample_weights     #
#####################################


def test_sample_weights() -> None:
    weights = _sample_weights(4, 2, make_torch_generator(1))
    assert objects_are_equal(weights, torch.randn(4, 2, generator=make_torch_generator(1)) / 2.0)


#####################################
#     Tests for _prepare_inputs     #
#####################################


def test_prepare_inputs_integer() -> None:
    assert objects_are_equal(_prepare_inputs(torch.tensor([[1, 2]]), 2), torch.tensor([[1.0, 2.0]]))


def test_prepare_inputs_incorrect_size() -> None:
    with pytest.raises(ValueError, match=r"last dimension of `inputs` has to be 3"):
        _prepare_inputs(torch.ones(4, 2), 3)


############################
#     Tests for Linear     #
############################


def test_linear_repr() -> None:
    assert repr(Linear(3, 2, seed=1)) == "Linear(in_size=3, out_size=2, bias=True, seed=1)"


@pytest.mark.parametrize("size", [(4,), (2, 5), (0,), ()])
def test_linear_apply_shape(size: tuple[int, ...]) -> None:
    assert Linear(3, 2).apply(torch.ones(*size, 3)).shape == (*size, 2)


def test_linear_apply_is_affine() -> None:
    mechanism = Linear(3, 2, seed=1)
    bias = mechanism.apply(torch.zeros(3))
    double = mechanism.apply(torch.full((3,), 2.0))
    assert double.allclose(2 * mechanism.apply(torch.ones(3)) - bias)


def test_linear_apply_without_bias() -> None:
    assert objects_are_equal(Linear(3, 2, bias=False).apply(torch.zeros(3)), torch.zeros(2))


def test_linear_apply_same_seed() -> None:
    inputs = torch.ones(3)
    assert objects_are_equal(Linear(3, 2, seed=1).apply(inputs), Linear(3, 2, seed=1).apply(inputs))


def test_linear_apply_different_seeds() -> None:
    inputs = torch.ones(3)
    assert not Linear(3, 2, seed=1).apply(inputs).equal(Linear(3, 2, seed=2).apply(inputs))


def test_linear_apply_does_not_use_the_global_rng() -> None:
    torch.manual_seed(1)
    Linear(3, 2).apply(torch.ones(3))
    after = torch.rand(1)
    torch.manual_seed(1)
    assert objects_are_equal(after, torch.rand(1))


def test_linear_apply_incorrect_size() -> None:
    with pytest.raises(ValueError, match=r"last dimension"):
        Linear(3, 2).apply(torch.ones(4))


@pytest.mark.parametrize(("in_size", "out_size", "name"), [(0, 1, "in_size"), (1, 0, "out_size")])
def test_linear_incorrect_size(in_size: int, out_size: int, name: str) -> None:
    with pytest.raises(ValueError, match=name):
        Linear(in_size, out_size)


def test_linear_incorrect_bias() -> None:
    with pytest.raises(TypeError, match=r"bias"):
        Linear(1, 1, bias=1)


def test_linear_incorrect_seed() -> None:
    with pytest.raises(TypeError, match=r"seed"):
        Linear(1, 1, seed=1.5)


#########################
#     Tests for MLP     #
#########################


def test_mlp_repr() -> None:
    assert repr(MLP(3, 4, 2, seed=1)) == "MLP(in_size=3, hidden_size=4, out_size=2, seed=1)"


@pytest.mark.parametrize("size", [(4,), (2, 5), (0,), ()])
def test_mlp_apply_shape(size: tuple[int, ...]) -> None:
    assert MLP(3, 4, 2).apply(torch.ones(*size, 3)).shape == (*size, 2)


def test_mlp_apply_is_not_affine() -> None:
    mechanism = MLP(1, 8, 1, seed=1)
    low, middle, high = (mechanism.apply(torch.full((1,), x)) for x in (-2.0, 0.0, 2.0))
    assert not middle.allclose((low + high) / 2)


def test_mlp_apply_same_seed() -> None:
    inputs = torch.ones(3)
    assert objects_are_equal(MLP(3, 4, 2, seed=1).apply(inputs), MLP(3, 4, 2, seed=1).apply(inputs))


def test_mlp_apply_different_seeds() -> None:
    inputs = torch.ones(3)
    assert not MLP(3, 4, 2, seed=1).apply(inputs).equal(MLP(3, 4, 2, seed=2).apply(inputs))


def test_mlp_apply_incorrect_size() -> None:
    with pytest.raises(ValueError, match=r"last dimension"):
        MLP(3, 4, 2).apply(torch.ones(4))


@pytest.mark.parametrize(
    ("sizes", "name"),
    [((0, 1, 1), "in_size"), ((1, 0, 1), "hidden_size"), ((1, 1, 0), "out_size")],
)
def test_mlp_incorrect_size(sizes: tuple[int, int, int], name: str) -> None:
    with pytest.raises(ValueError, match=name):
        MLP(*sizes)


def test_mlp_incorrect_seed() -> None:
    with pytest.raises(TypeError, match=r"seed"):
        MLP(1, 1, 1, seed="a")
