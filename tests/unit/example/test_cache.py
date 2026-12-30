from __future__ import annotations

import torch
from coola.equality import objects_are_equal

from startorch.example import Cache, SwissRoll
from startorch.utils.seed import get_torch_generator

###########################
#     Tests for Cache     #
###########################


def test_cache_generate_cached() -> None:
    generator = Cache(SwissRoll())
    rng = get_torch_generator(1)
    assert objects_are_equal(generator.generate((4,), rng=rng), generator.generate((4,), rng=rng))


def test_cache_generate_new_size() -> None:
    generator = Cache(SwissRoll())
    generator.generate((4,))
    assert generator.generate((2,))["target"].shape == (2,)


def test_cache_generate_returns_copies() -> None:
    generator = Cache(SwissRoll())
    first = generator.generate((4,), rng=get_torch_generator(1))
    expected = first["target"].clone()
    first["target"].add_(1)
    assert torch.equal(generator.generate((4,))["target"], expected)
