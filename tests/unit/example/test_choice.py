from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.example import Choice, Fields, Vanilla
from startorch.utils.seed import get_torch_generator

############################
#     Tests for Choice     #
############################


def test_choice_generate_values() -> None:
    generator = Choice([Fields({"a": 0.0}), Fields({"a": 1.0})])
    batch = generator.generate((100,), rng=get_torch_generator(1))
    assert torch.equal(batch["a"].unique(), torch.tensor([0.0, 1.0]))


def test_choice_generate_weights() -> None:
    generator = Choice([Fields({"a": 0.0}), Fields({"a": 1.0})], weights=[0.0, 1.0])
    assert objects_are_equal(generator.generate((3,)), {"a": torch.ones(3)})


def test_choice_generate_empty_batch() -> None:
    assert objects_are_equal(Choice([Fields({"a": 0.0})]).generate((0,)), {"a": torch.ones(0)})


def test_choice_generate_same_random_seed() -> None:
    generator = Choice([Fields({"a": 0.0}), Fields({"a": 1.0})])
    assert objects_are_equal(
        generator.generate((20,), rng=get_torch_generator(1)),
        generator.generate((20,), rng=get_torch_generator(1)),
    )


def test_choice_generate_different_keys() -> None:
    generator = Choice([Fields({"a": 0.0}), Fields({"b": 1.0})])
    with pytest.raises(KeyError, match=r"different keys"):
        generator.generate((100,), rng=get_torch_generator(1))


def test_choice_generate_empty_size() -> None:
    with pytest.raises(ValueError, match=r"at least one dimension"):
        Choice([Fields({"a": 0.0})]).generate(())


def test_choice_no_generator() -> None:
    with pytest.raises(ValueError, match=r"generators must not be empty"):
        Choice([])


def test_choice_generate_different_keys_generator_without_row() -> None:
    generator = Choice([Fields({"a": 0.0}), Fields({"b": 1.0})], weights=[1.0, 0.0])
    with pytest.raises(KeyError, match=r"different keys"):
        generator.generate((2,))


def test_choice_generate_dtype_of_generator_without_row() -> None:
    generator = Choice([Vanilla({"a": [1, 1]}), Vanilla({"a": [0.5, 0.5]})], weights=[1.0, 0.0])
    assert objects_are_equal(generator.generate((2,)), {"a": torch.tensor([1.0, 1.0])})


def test_choice_generate_different_trailing_shapes() -> None:
    generator = Choice(
        [Vanilla({"a": torch.zeros(2, 2)}), Vanilla({"a": torch.zeros(2, 3)})], weights=[1.0, 0.0]
    )
    with pytest.raises(ValueError, match=r"different trailing shapes"):
        generator.generate((2,))


def test_choice_does_not_share_weights() -> None:
    weights = torch.tensor([1.0, 0.0])
    generator = Choice([Vanilla({"a": [0, 0, 0]}), Vanilla({"a": [1, 1, 1]})], weights=weights)
    weights[0] = 0.0
    weights[1] = 1.0
    assert "1., 0." in repr(generator)
