from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core.keys import Keys
from startorch.laws import Permutation


def keys(num_examples: int) -> Keys:
    return Keys((1, 2), torch.arange(num_examples))


#################################
#     Tests for Permutation     #
#################################


def test_permutation_sample_rows_and_columns() -> None:
    values = Permutation(size=4).sample(5, rng=1)
    assert objects_are_equal(values.sum(dim=1) * values.sum(dim=2), torch.ones(5, 4))


def test_permutation_sample_shape() -> None:
    assert Permutation(size=2, shape=(3,)).sample(4).shape == (4, 3, 2, 2)


def test_permutation_core_shape() -> None:
    assert Permutation(size=3).core_shape({}) == (3, 3)


def test_permutation_noise() -> None:
    noise = Permutation(size=3).noise((2, 3, 3), keys=keys(2))
    assert noise.shape == (2, 3)


def test_permutation_transform() -> None:
    values = Permutation(size=2).transform(torch.tensor([0.9, 0.1]))
    assert objects_are_equal(values, torch.tensor([[0.0, 1.0], [1.0, 0.0]]))


def test_permutation_incorrect_size_type() -> None:
    with pytest.raises(TypeError, match=r"size"):
        Permutation(size=2.0)


def test_permutation_incorrect_size() -> None:
    with pytest.raises(ValueError, match=r"size"):
        Permutation(size=0)
