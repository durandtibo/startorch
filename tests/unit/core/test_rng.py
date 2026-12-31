from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.core.rng import derive_seed, split

#################################
#     Tests for derive_seed     #
#################################


def test_derive_seed() -> None:
    # the first 8 bytes of the SHA-256 of "1:2", shifted by one bit
    assert derive_seed(1, 2) == 3719260088301377541


def test_derive_seed_name_as_string() -> None:
    assert derive_seed(1, "2") == derive_seed(1, 2)


@pytest.mark.parametrize(("seed", "name"), [(1, 3), (2, 2), (1, "a")])
def test_derive_seed_different(seed: int, name: str | int) -> None:
    assert derive_seed(seed, name) != derive_seed(1, 2)


###########################
#     Tests for split     #
###########################


def draw(rng: torch.Generator) -> torch.Tensor:
    return torch.rand(4, generator=rng)


def test_split_names() -> None:
    assert list(split(make_torch_generator(1), ["b", "a"])) == ["b", "a"]


def test_split_different_streams() -> None:
    streams = split(make_torch_generator(1), ["a", "b"])
    assert not torch.equal(draw(streams["a"]), draw(streams["b"]))


def test_split_same_values_with_another_name() -> None:
    assert objects_are_equal(
        draw(split(make_torch_generator(1), ["a"])["a"]),
        draw(split(make_torch_generator(1), ["b", "a"])["a"]),
    )


@pytest.mark.parametrize("names", [[], ["a"], ["a", "b", "c"]])
def test_split_draws_one_value(names: list[str]) -> None:
    rng, expected = make_torch_generator(1), make_torch_generator(1)
    split(rng, names)
    split(expected, ["x"])
    assert objects_are_equal(draw(rng), draw(expected))


def test_split_advances_rng() -> None:
    rng = make_torch_generator(1)
    first = draw(split(rng, ["a"])["a"])
    assert not torch.equal(first, draw(split(rng, ["a"])["a"]))


def test_split_global_generator() -> None:
    torch.manual_seed(1)
    first = draw(split(None, ["a"])["a"])
    torch.manual_seed(1)
    assert objects_are_equal(draw(split(None, ["a"])["a"]), first)


def test_split_device() -> None:
    assert split(make_torch_generator(1), ["a"])["a"].device == torch.device("cpu")


def test_split_repeated_name() -> None:
    with pytest.raises(ValueError, match=r"names of the streams have to be different"):
        split(make_torch_generator(1), ["a", "a"])


def test_split_repeated_name_draws_nothing() -> None:
    rng = make_torch_generator(1)
    with pytest.raises(ValueError, match=r"have to be different"):
        split(rng, ["a", "a"])
    assert objects_are_equal(draw(rng), draw(make_torch_generator(1)))
