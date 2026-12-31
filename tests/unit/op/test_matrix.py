from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.core import Field, Op, Var
from startorch.op import MaskSquare, Normalize
from startorch.op.matrix import _mask_square_matrices

###############################
#     Tests for Normalize     #
###############################


def test_normalize_transform() -> None:
    values = Normalize().apply(torch.tensor([[1.0, 3.0]]))
    assert torch.equal(values, torch.tensor([[0.25, 0.75]]))


def test_normalize_transform_p2() -> None:
    values = Normalize(p=2.0, dim=0).apply(torch.tensor([[3.0], [4.0]]))
    assert torch.allclose(values, torch.tensor([[0.6], [0.8]]))


def test_normalize_transform_complex() -> None:
    values = Normalize(p=2).apply(torch.tensor([3.0 + 0.0j, 4.0j]))
    assert values.allclose(torch.tensor([0.6 + 0.0j, 0.8j]))


################################
#     Tests for MaskSquare     #
################################


def test_mask_square_transform() -> None:
    values = MaskSquare(num_mask=2).apply(torch.ones(5, 5), rng=make_torch_generator(1))
    assert torch.equal(values.sum(dim=1), torch.full((5,), 3.0))


@pytest.mark.parametrize("p", [0.0, -1.0, math.nan])
def test_normalize_incorrect_p(p: float) -> None:
    with pytest.raises(ValueError, match=r"p must be greater than 0"):
        Normalize(p=p)


def test_normalize_incorrect_dim() -> None:
    with pytest.raises(TypeError, match=r"dim must be an int"):
        Normalize(dim=1.5)


def test_mask_square_negative_num_mask() -> None:
    with pytest.raises(ValueError, match=r"num_mask must be greater than or equal to 0"):
        MaskSquare(-1)


def test_mask_square_transform_batch() -> None:
    values = MaskSquare(num_mask=2).apply(torch.ones(2, 3, 5, 5), rng=make_torch_generator(1))
    assert objects_are_equal(values.sum(dim=-1), torch.full((2, 3, 5), 3.0))


def test_mask_square_transform_does_not_change_input() -> None:
    matrix = torch.ones(3, 3)
    MaskSquare(num_mask=1).apply(matrix)
    assert torch.equal(matrix, torch.ones(3, 3))


###########################################
#     Tests for _mask_square_matrices     #
###########################################


@pytest.mark.parametrize("num_mask", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("dtype", [torch.long, torch.float])
def test_mask_square_matrices_rows(num_mask: int, dtype: torch.dtype) -> None:
    out = _mask_square_matrices(torch.ones(5, 5, dtype=dtype), num_mask)
    assert objects_are_equal(out.eq(0).sum(dim=1), torch.full((5,), num_mask))


@pytest.mark.parametrize("num_mask", [0, 1, 2, 3, 4, 5])
def test_mask_square_matrices_columns(num_mask: int) -> None:
    out = _mask_square_matrices(torch.ones(5, 5), num_mask)
    assert objects_are_equal(out.eq(0).sum(dim=0), torch.full((5,), num_mask))


def test_mask_square_matrices_keeps_values() -> None:
    matrix = torch.arange(1, 10).view(3, 3)
    out = _mask_square_matrices(matrix, 1, rng=make_torch_generator(1))
    assert torch.all((out == matrix) | (out == 0))


@pytest.mark.parametrize("size", [(0, 3, 3), (2, 0, 0), (0, 0)])
def test_mask_square_matrices_empty(size: tuple[int, ...]) -> None:
    assert _mask_square_matrices(torch.ones(size), 0).shape == size


def test_mask_square_matrices_independent_masks() -> None:
    out = _mask_square_matrices(torch.ones(2, 8, 8), 4, rng=make_torch_generator(1))
    assert not torch.equal(out[0], out[1])


@pytest.mark.parametrize("size", [(5,), (5, 4), (2, 5, 4)])
def test_mask_square_matrices_incorrect_shape(size: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"Expected a tensor of shape \(\*, n, n\)"):
        _mask_square_matrices(torch.ones(size), 1)


def test_mask_square_matrices_too_many_values() -> None:
    with pytest.raises(ValueError, match=r"Incorrect number of values to mask: 6"):
        _mask_square_matrices(torch.ones(5, 5), 6)


def test_mask_square_matrices_same_random_seed() -> None:
    assert objects_are_equal(
        _mask_square_matrices(torch.ones(5, 5), 2, rng=make_torch_generator(1)),
        _mask_square_matrices(torch.ones(5, 5), 2, rng=make_torch_generator(1)),
    )


def test_mask_square_matrices_different_random_seeds() -> None:
    assert not objects_are_equal(
        _mask_square_matrices(torch.ones(5, 5), 2, rng=make_torch_generator(1)),
        _mask_square_matrices(torch.ones(5, 5), 2, rng=make_torch_generator(2)),
    )


@pytest.mark.parametrize("dtype", [torch.long, torch.bool])
def test_normalize_transform_not_floating(dtype: torch.dtype) -> None:
    with pytest.raises(TypeError, match=r"Expected a floating tensor"):
        Normalize().apply(torch.ones(2, 3, dtype=dtype))


@pytest.mark.parametrize(("shape", "dim"), [((2, 3), 2), ((2, 3), -3), ((), -1)])
def test_normalize_transform_incorrect_dim(shape: tuple[int, ...], dim: int) -> None:
    with pytest.raises(ValueError, match=r"dim.*range"):
        Normalize(dim=dim).apply(torch.ones(shape))


@pytest.mark.parametrize("dim", [0, -2])
def test_normalize_transform_boundary_dim(dim: int) -> None:
    assert Normalize(dim=dim).apply(torch.ones(2, 3)).equal(torch.full((2, 3), 0.5))


def test_normalize_incorrect_p_type() -> None:
    with pytest.raises(TypeError, match=r"p must be a real number"):
        Normalize(p=True)


@pytest.mark.parametrize(
    ("operation", "inputs", "output"),
    [
        (Normalize(), [Field("float", (3,), time=True)], Field("float", (3,), time=True)),
        (MaskSquare(1), [Field("int", (3,), time=True)], Field("int", (3,), time=True)),
    ],
)
def test_matrix_infer(operation: Op, inputs: list[Field], output: Field) -> None:
    assert operation.infer(*inputs) == output


def test_normalize_infer_integers() -> None:
    with pytest.raises(TypeError, match=r"`inputs` has to be floating"):
        Normalize().infer(Field("int"))


@pytest.mark.parametrize("dim", [-2, -1, 1, 2])
def test_normalize_infer_var(dim: int) -> None:
    assert Normalize(dim=dim).infer_var(Var("float", (2, 3))) == Var("float", (2, 3))


@pytest.mark.parametrize("dim", [-3, 0, 3])
def test_normalize_infer_var_incorrect_dim(dim: int) -> None:
    with pytest.raises(ValueError, match=r"has to be an event dimension"):
        Normalize(dim=dim).infer_var(Var("float", (2, 3)))


def test_mask_square_infer_var() -> None:
    assert MaskSquare(num_mask=1).infer_var(Var("float", (3, 3))) == Var("float", (3, 3))


@pytest.mark.parametrize("shape", [(3, 2), (2, 2)])
def test_mask_square_infer_var_incorrect_shape(shape: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match=r"needs square matrices"):
        MaskSquare(num_mask=3).infer_var(Var("float", shape))
