from __future__ import annotations

import torch
from coola.random import make_torch_generator

from startorch.utils.tensor import linear, shuffle_batch, sine_wave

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
