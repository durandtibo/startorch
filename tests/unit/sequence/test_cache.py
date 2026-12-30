from __future__ import annotations

import pytest
import torch
from coola.random import make_torch_generator

from startorch.sequence import Arange, Cache
from startorch.tensor import Uniform

###########################
#     Tests for Cache     #
###########################


def test_cache_generate_cached() -> None:
    generator = Cache(Uniform())
    expected = generator.generate((4, 12), rng=make_torch_generator(1))
    assert torch.equal(generator.generate((4, 12), rng=make_torch_generator(2)), expected)


def test_cache_generate_new_size() -> None:
    generator = Cache(Arange())
    generator.generate((4, 12))
    assert generator.generate((2, 7)).shape == (2, 7)


def test_cache_generate_returns_copy() -> None:
    generator = Cache(Arange())
    first = generator.generate((2, 4))
    expected = first.clone()
    first.add_(1)
    assert torch.equal(generator.generate((2, 4)), expected)


def test_cache_generate_incorrect_size() -> None:
    generator = Cache(Arange())
    with pytest.raises(ValueError, match=r"at least 2 dimensions"):
        generator.generate((4,))
