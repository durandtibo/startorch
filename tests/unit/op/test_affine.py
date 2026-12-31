from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.core import Field, Op
from startorch.op import MLP, Affine
from startorch.op.affine import _prepare_inputs, _sample_weights, _validate_dimension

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
#     Tests for Affine     #
############################


def test_affine_repr() -> None:
    assert repr(Affine(3, 2, seed=1)) == "Affine(in_size=3, out_size=2, bias=True, seed=1)"


@pytest.mark.parametrize("size", [(4,), (2, 5), (0,), ()])
def test_affine_apply_shape(size: tuple[int, ...]) -> None:
    assert Affine(3, 2, seed=1).apply(torch.ones(*size, 3)).shape == (*size, 2)


def test_affine_apply_is_affine() -> None:
    mechanism = Affine(3, 2, seed=1)
    bias = mechanism.apply(torch.zeros(3))
    double = mechanism.apply(torch.full((3,), 2.0))
    assert double.allclose(2 * mechanism.apply(torch.ones(3)) - bias)


def test_affine_apply_without_bias() -> None:
    assert objects_are_equal(Affine(3, 2, bias=False, seed=1).apply(torch.zeros(3)), torch.zeros(2))


def test_affine_apply_same_seed() -> None:
    inputs = torch.ones(3)
    assert objects_are_equal(Affine(3, 2, seed=1).apply(inputs), Affine(3, 2, seed=1).apply(inputs))


def test_affine_apply_different_seeds() -> None:
    inputs = torch.ones(3)
    assert not Affine(3, 2, seed=1).apply(inputs).equal(Affine(3, 2, seed=2).apply(inputs))


def test_affine_apply_does_not_use_the_global_rng() -> None:
    torch.manual_seed(1)
    Affine(3, 2, seed=1).apply(torch.ones(3))
    after = torch.rand(1)
    torch.manual_seed(1)
    assert objects_are_equal(after, torch.rand(1))


def test_affine_apply_incorrect_size() -> None:
    with pytest.raises(ValueError, match=r"last dimension"):
        Affine(3, 2, seed=1).apply(torch.ones(4))


@pytest.mark.parametrize(("in_size", "out_size", "name"), [(0, 1, "in_size"), (1, 0, "out_size")])
def test_affine_incorrect_size(in_size: int, out_size: int, name: str) -> None:
    with pytest.raises(ValueError, match=name):
        Affine(in_size, out_size, seed=1)


def test_affine_incorrect_bias() -> None:
    with pytest.raises(TypeError, match=r"bias"):
        Affine(1, 1, bias=1, seed=1)


def test_affine_incorrect_seed() -> None:
    with pytest.raises(TypeError, match=r"seed"):
        Affine(1, 1, seed=1.5)


#########################
#     Tests for MLP     #
#########################


def test_mlp_repr() -> None:
    assert repr(MLP(3, 4, 2, seed=1)) == "MLP(in_size=3, hidden_size=4, out_size=2, seed=1)"


@pytest.mark.parametrize("size", [(4,), (2, 5), (0,), ()])
def test_mlp_apply_shape(size: tuple[int, ...]) -> None:
    assert MLP(3, 4, 2, seed=1).apply(torch.ones(*size, 3)).shape == (*size, 2)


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
        MLP(3, 4, 2, seed=1).apply(torch.ones(4))


@pytest.mark.parametrize(
    ("sizes", "name"),
    [((0, 1, 1), "in_size"), ((1, 0, 1), "hidden_size"), ((1, 1, 0), "out_size")],
)
def test_mlp_incorrect_size(sizes: tuple[int, int, int], name: str) -> None:
    with pytest.raises(ValueError, match=name):
        MLP(*sizes, seed=1)


def test_mlp_incorrect_seed() -> None:
    with pytest.raises(TypeError, match=r"seed"):
        MLP(1, 1, 1, seed="a")


@pytest.mark.parametrize(
    ("operation", "inputs", "output"),
    [
        (Affine(3, 2, seed=1), [Field("float", (3,), time=True)], Field("float", (2,), time=True)),
        (Affine(3, 2, seed=1), [Field()], Field("float", (2,))),
        (MLP(3, 4, 2, seed=1), [Field("float", (3,), time=True)], Field("float", (2,), time=True)),
    ],
)
def test_affine_infer(operation: Op, inputs: list[Field], output: Field) -> None:
    assert operation.infer(*inputs) == output


def test_affine_infer_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"`inputs` has to have 4 features"):
        Affine(4, 1, seed=1).infer(Field(shape=(3,)))


def test_mlp_infer_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"`inputs` has to have 4 features"):
        MLP(4, 2, 1, seed=1).infer(Field(shape=(3,)))
