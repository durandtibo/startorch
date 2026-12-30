from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.utils.seed import get_torch_generator
from startorch.utils.tensor import circulant, linear, shapes_are_equal, shuffle_batch, sine_wave

######################################
#     Tests for shapes_are_equal     #
######################################


def test_shapes_are_equal_0_tensor() -> None:
    assert not shapes_are_equal([])


def test_shapes_are_equal_1_tensor() -> None:
    assert shapes_are_equal([torch.rand(2, 3)])


@pytest.mark.parametrize("shape", [(4,), (2, 3), (2, 3, 4)])
def test_shapes_are_equal_true_2_tensors(shape: tuple[int, ...]) -> None:
    assert shapes_are_equal([torch.rand(*shape), torch.rand(*shape)])


def test_shapes_are_equal_true_3_tensors() -> None:
    assert shapes_are_equal([torch.rand(2, 3), torch.zeros(2, 3), torch.ones(2, 3)])


def test_shapes_are_equal_false_2_tensors() -> None:
    assert not shapes_are_equal([torch.rand(2, 3), torch.rand(2, 3, 1)])


def test_shapes_are_equal_false_3_tensors() -> None:
    assert not shapes_are_equal([torch.rand(2, 3), torch.zeros(2, 3, 4), torch.ones(2)])


###############################
#     Tests for circulant     #
###############################


def test_circulant_dim_1() -> None:
    assert objects_are_equal(circulant(torch.tensor([1])), torch.tensor([[1]]))


def test_circulant_dim_2() -> None:
    assert objects_are_equal(circulant(torch.tensor([1, 2])), torch.tensor([[1, 2], [2, 1]]))


def test_circulant_dim_4() -> None:
    assert objects_are_equal(
        circulant(torch.tensor([1, 2, 3, 0])),
        torch.tensor([[1, 2, 3, 0], [0, 1, 2, 3], [3, 0, 1, 2], [2, 3, 0, 1]]),
    )


def test_circulant_long() -> None:
    assert objects_are_equal(
        circulant(torch.tensor([1, 2, 3, 0])),
        torch.tensor([[1, 2, 3, 0], [0, 1, 2, 3], [3, 0, 1, 2], [2, 3, 0, 1]]),
    )


def test_circulant_float() -> None:
    assert objects_are_equal(
        circulant(torch.tensor([1.0, 2.0, 3.0, 0.0])),
        torch.tensor(
            [[1.0, 2.0, 3.0, 0.0], [0.0, 1.0, 2.0, 3.0], [3.0, 0.0, 1.0, 2.0], [2.0, 3.0, 0.0, 1.0]]
        ),
    )


def test_circulant_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"Expected a vector but received a 2-d tensor"):
        circulant(torch.tensor([[1, 2]]))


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


def test_circulant_empty() -> None:
    assert torch.equal(circulant(torch.arange(0)), torch.empty(0, 0, dtype=torch.long))


###################################
#     Tests for shuffle_batch     #
###################################


def test_shuffle_batch() -> None:
    batch = shuffle_batch(
        {"a": torch.arange(5), "b": torch.arange(5) * 10}, rng=get_torch_generator(1)
    )
    assert torch.equal(batch["a"] * 10, batch["b"])


def test_shuffle_batch_permutation() -> None:
    batch = shuffle_batch({"a": torch.arange(5)}, rng=get_torch_generator(1))
    assert torch.equal(batch["a"], torch.randperm(5, generator=get_torch_generator(1)))


def test_shuffle_batch_does_not_change_input() -> None:
    data = {"a": torch.arange(5)}
    shuffle_batch(data, rng=get_torch_generator(1))
    assert torch.equal(data["a"], torch.arange(5))


def test_shuffle_batch_zero_examples() -> None:
    assert shuffle_batch({"a": torch.zeros(0, 2)})["a"].shape == (0, 2)
