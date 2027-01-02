from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.random import make_torch_generator

from startorch.utils.tensor import (
    _decode_floats,
    add_gaussian_noise,
    compute_cholesky,
    find_grad_tensor,
    insert_dims,
    linear,
    make_tensor,
    shuffle_batch,
    sine_wave,
    solve_linear_recurrence,
    to_data_tensor,
)

############################
#     Tests for linear     #
############################


def test_linear() -> None:
    assert torch.equal(
        linear(torch.tensor([2.0]), torch.tensor(3.0), torch.tensor(1.0)), torch.tensor([7.0])
    )


###############################
#     Tests for sine_wave     #
###############################


def test_sine_wave() -> None:
    values = sine_wave(
        torch.tensor([0.0, 1.0]), torch.tensor(0.25), torch.tensor(0.0), torch.tensor(2.0)
    )
    assert torch.allclose(values, torch.tensor([0.0, 2.0]))


###################################
#     Tests for shuffle_batch     #
###################################


def test_shuffle_batch() -> None:
    batch = shuffle_batch(
        {"a": torch.arange(5), "b": torch.arange(5) * 10}, rng=make_torch_generator(1)
    )
    assert torch.equal(batch["a"] * 10, batch["b"])


def test_shuffle_batch_permutation() -> None:
    batch = shuffle_batch({"a": torch.arange(5)}, rng=make_torch_generator(1))
    assert torch.equal(batch["a"], torch.randperm(5, generator=make_torch_generator(1)))


def test_shuffle_batch_does_not_change_input() -> None:
    data = {"a": torch.arange(5)}
    shuffle_batch(data, rng=make_torch_generator(1))
    assert torch.equal(data["a"], torch.arange(5))


def test_shuffle_batch_zero_examples() -> None:
    assert shuffle_batch({"a": torch.zeros(0, 2)})["a"].shape == (0, 2)


########################################
#     Tests for add_gaussian_noise     #
########################################


def test_add_gaussian_noise() -> None:
    values = torch.zeros(2, 3)
    expected = 2.0 * torch.randn(2, 3, generator=make_torch_generator(1))
    assert torch.equal(add_gaussian_noise(values, 2.0, rng=make_torch_generator(1)), expected)


def test_add_gaussian_noise_does_not_change_input() -> None:
    values = torch.zeros(2)
    add_gaussian_noise(values, 1.0, rng=make_torch_generator(1))
    assert torch.equal(values, torch.zeros(2))


def test_add_gaussian_noise_zero_std_returns_values() -> None:
    values = torch.ones(2)
    assert add_gaussian_noise(values, 0.0) is values


def test_add_gaussian_noise_zero_std_draws_nothing() -> None:
    rng = make_torch_generator(1)
    state = rng.get_state()
    add_gaussian_noise(torch.ones(2), 0.0, rng=rng)
    assert torch.equal(rng.get_state(), state)


@pytest.mark.parametrize("shape", [(0,), (2, 0), ()])
def test_add_gaussian_noise_shape(shape: tuple[int, ...]) -> None:
    assert add_gaussian_noise(torch.zeros(shape), 1.0).shape == shape


######################################
#     Tests for compute_cholesky     #
######################################


def test_compute_cholesky() -> None:
    factor = compute_cholesky(torch.tensor([[4.0, 2.0], [2.0, 5.0]]))
    assert objects_are_equal(factor, torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float64))


def test_compute_cholesky_empty() -> None:
    assert compute_cholesky(torch.ones(0, 0)).shape == (0, 0)


@pytest.mark.parametrize("shape", [(2,), (2, 3), (2, 2, 2)])
def test_compute_cholesky_not_square(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"`cov` has to be a square matrix"):
        compute_cholesky(torch.ones(shape), "cov")


def test_compute_cholesky_not_finite() -> None:
    with pytest.raises(ValueError, match=r"All the `covariance` values have to be finite"):
        compute_cholesky(torch.tensor([[math.nan]]))


def test_compute_cholesky_not_symmetric() -> None:
    with pytest.raises(ValueError, match=r"`covariance` has to be symmetric"):
        compute_cholesky(torch.tensor([[1.0, 0.5], [0.0, 1.0]]))


def test_compute_cholesky_not_positive_definite() -> None:
    with pytest.raises(ValueError, match=r"`covariance` has to be positive definite"):
        compute_cholesky(torch.ones(2, 2))


def test_compute_cholesky_does_not_modify_the_input() -> None:
    covariance = torch.eye(2) * 4
    compute_cholesky(covariance)
    assert objects_are_equal(covariance, torch.eye(2) * 4)


#################################
#     Tests for make_tensor     #
#################################


def test_make_tensor() -> None:
    assert objects_are_equal(
        make_tensor([1, 2, 3, 4], dtype="float64", shape=[2, 2]),
        torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64),
    )


def test_make_tensor_empty() -> None:
    assert make_tensor([], dtype="int64", shape=[0, 3]).shape == (0, 3)


def test_make_tensor_scalar() -> None:
    assert objects_are_equal(make_tensor(1.5, dtype="float32", shape=[]), torch.tensor(1.5))


def test_make_tensor_incorrect_dtype() -> None:
    with pytest.raises(TypeError, match=r"Incorrect data type"):
        make_tensor([1], dtype="abc", shape=[1])


def test_make_tensor_non_finite_names() -> None:
    assert objects_are_equal(
        make_tensor([["inf", "-inf"]], dtype="float32", shape=[1, 2]),
        torch.tensor([[math.inf, -math.inf]]),
    )


####################################
#     Tests for _decode_floats     #
####################################


def test_decode_floats() -> None:
    assert _decode_floats([["inf", 1.0], ["-inf"]]) == [[math.inf, 1.0], [-math.inf]]


def test_decode_floats_does_not_modify_input() -> None:
    data = [["inf"]]
    _decode_floats(data)
    assert data == [["inf"]]


####################################
#     Tests for to_data_tensor     #
####################################


def test_to_data_tensor_tensor() -> None:
    value = torch.ones(2)
    assert to_data_tensor(value) is value


@pytest.mark.parametrize(
    ("data", "expected"),
    [(1.0, torch.tensor(1.0)), ([1, 2], torch.tensor([1, 2])), ([], torch.tensor([]))],
)
def test_to_data_tensor_data(data: float | list, expected: torch.Tensor) -> None:
    assert objects_are_equal(to_data_tensor(data), expected)


def test_to_data_tensor_meta_default_device() -> None:
    with torch.device("meta"):
        value = to_data_tensor([1.0])
    assert value.device == torch.device("cpu")


#################################
#     Tests for insert_dims     #
#################################


def test_insert_dims() -> None:
    assert insert_dims(torch.ones(2, 3), 4).shape == (2, 1, 1, 3)


def test_insert_dims_same_ndim() -> None:
    assert insert_dims(torch.ones(2, 3), 2).shape == (2, 3)


def test_insert_dims_empty_batch() -> None:
    assert insert_dims(torch.ones(0, 3), 3).shape == (0, 1, 3)


def test_insert_dims_after_the_dim() -> None:
    assert insert_dims(torch.ones(2, 3), 4, dim=2).shape == (2, 3, 1, 1)


######################################
#     Tests for find_grad_tensor     #
######################################


@pytest.mark.parametrize("data", [1.0, [], [1.0, 2.0], [torch.ones(2)], torch.ones(2)])
def test_find_grad_tensor_none(data: object) -> None:
    assert find_grad_tensor(data) is None


def test_find_grad_tensor_nested() -> None:
    tensor = torch.ones((), requires_grad=True)
    assert find_grad_tensor([[1.0], (2.0, tensor)]) is tensor


def test_to_data_tensor_list_keeps_gradients() -> None:
    tensor = torch.tensor(2.0, requires_grad=True)
    to_data_tensor([[tensor, 1.0], [3, tensor]]).sum().backward()
    assert objects_are_equal(tensor.grad, torch.tensor(2.0))


def test_to_data_tensor_list_with_gradients_values() -> None:
    tensor = torch.tensor(2.0, requires_grad=True)
    assert objects_are_equal(to_data_tensor([tensor, 1]).detach(), torch.tensor([2.0, 1.0]))


#############################################
#     Tests for solve_linear_recurrence     #
#############################################


def test_solve_linear_recurrence() -> None:
    forcing = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    assert objects_are_allclose(
        solve_linear_recurrence(forcing, [0.5, 0.25]), torch.tensor([[1.0, 2.5, 4.5, 6.875]])
    )


def test_solve_linear_recurrence_event() -> None:
    forcing = torch.tensor([[[1.0, 2.0], [0.0, 0.0]]])
    assert objects_are_allclose(
        solve_linear_recurrence(forcing, [0.5]), torch.tensor([[[1.0, 2.0], [0.5, 1.0]]])
    )


def test_solve_linear_recurrence_more_coefficients_than_steps() -> None:
    assert objects_are_allclose(
        solve_linear_recurrence(torch.tensor([[1.0, 0.0]]), [0.5, 0.2, 0.1]),
        torch.tensor([[1.0, 0.5]]),
    )


def test_solve_linear_recurrence_no_coefficient() -> None:
    assert objects_are_equal(
        solve_linear_recurrence(torch.tensor([[1.0, 2.0]]), []), torch.tensor([[1.0, 2.0]])
    )


def test_solve_linear_recurrence_no_step() -> None:
    assert solve_linear_recurrence(torch.zeros(2, 0), [0.5]).shape == (2, 0)


def test_solve_linear_recurrence_float64() -> None:
    forcing = torch.ones(1, 3, dtype=torch.float64)
    assert solve_linear_recurrence(forcing, [0.5]).dtype == torch.float64
