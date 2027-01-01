from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.utils.scores import crps

##########################
#     Tests for crps     #
##########################


def test_crps() -> None:
    assert objects_are_equal(
        crps(torch.tensor([[0.0, 1.0], [2.0, 1.0]]), torch.tensor([1.0, 3.0])),
        torch.tensor([0.5, 2.0]),
    )


def test_crps_one_sample_is_the_absolute_error() -> None:
    assert objects_are_equal(crps(torch.tensor([[3.0]]), torch.tensor([1.0])), torch.tensor([2.0]))


def test_crps_unsorted_samples() -> None:
    # |x - y| = (1 + 0 + 2) / 3, and the sum over the pairs is 12 of 2 * 9
    value = crps(torch.tensor([2.0, 1.0, -1.0]), torch.tensor(1.0))
    assert objects_are_allclose(value, torch.tensor(0.3333333333333333))


def test_crps_integers() -> None:
    assert objects_are_equal(crps(torch.tensor([0, 2]), torch.tensor(1)), torch.tensor(0.5))


def test_crps_does_not_modify_the_samples() -> None:
    samples = torch.tensor([2.0, 1.0])
    crps(samples, torch.tensor(0.0))
    assert objects_are_equal(samples, torch.tensor([2.0, 1.0]))


@pytest.mark.parametrize("shape", [(0, 2), (2,), (3, 1)])
def test_crps_incorrect_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"`samples` has to have the shape"):
        crps(torch.zeros(shape), torch.zeros(2))
