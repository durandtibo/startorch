from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.compose import Choice, Vanilla
from startorch.core import Field, Full
from startorch.example import Graph
from startorch.tensor import Normal, Shaped, Uniform

############################
#     Tests for Choice     #
############################


def test_choice_generate_values() -> None:
    generator = Choice([Graph({"a": 0.0}), Graph({"a": 1.0})])
    batch = generator.generate((100,), rng=make_torch_generator(1))
    assert torch.equal(batch["a"].unique(), torch.tensor([0.0, 1.0]))


def test_choice_generate_weights() -> None:
    generator = Choice([Graph({"a": 0.0}), Graph({"a": 1.0})], weights=[0.0, 1.0])
    assert objects_are_equal(generator.generate((3,)), {"a": torch.ones(3)})


def test_choice_generate_empty_batch() -> None:
    assert objects_are_equal(Choice([Graph({"a": 0.0})]).generate((0,)), {"a": torch.ones(0)})


def test_choice_generate_same_random_seed() -> None:
    generator = Choice([Graph({"a": 0.0}), Graph({"a": 1.0})])
    assert objects_are_equal(
        generator.generate((20,), rng=make_torch_generator(1)),
        generator.generate((20,), rng=make_torch_generator(1)),
    )


def test_choice_generate_different_keys() -> None:
    with pytest.raises(KeyError, match=r"different keys"):
        Choice([Graph({"a": 0.0}), Graph({"b": 1.0})])


def test_choice_generate_empty_size() -> None:
    with pytest.raises(ValueError, match=r"at least 1 dimension"):
        Choice([Graph({"a": 0.0})]).generate(())


def test_choice_no_generator() -> None:
    with pytest.raises(ValueError, match=r"generators must not be empty"):
        Choice([])


def test_choice_different_keys_generator_without_weight() -> None:
    with pytest.raises(KeyError, match=r"different keys"):
        Choice([Graph({"a": 0.0}), Graph({"b": 1.0})], weights=[1.0, 0.0])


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


@pytest.mark.parametrize("size", [(8,), (8, 3), (8, 3, 2), (0, 3)])
def test_choice_generate_shape(size: tuple[int, ...]) -> None:
    assert Choice([Uniform(), Normal()]).generate(size).shape == size


def test_choice_generate_per_example() -> None:
    values = Choice([Full(0.0), Full(1.0)]).generate((100, 3), rng=make_torch_generator(1))
    assert torch.equal(values.sum(dim=1).unique(), torch.tensor([0.0, 3.0]))


def test_choice_generate_single_generator() -> None:
    assert torch.equal(Choice([Full(2.0)]).generate((3,)), torch.tensor([2.0, 2.0, 2.0]))


def test_choice_generate_generator_without_row() -> None:
    generator = Choice([Full(0.0), Full(1.0)], weights=[1.0, 0.0])
    assert torch.equal(generator.generate((3,)), torch.tensor([0.0, 0.0, 0.0]))


def test_choice_generate_promotes_dtype() -> None:
    generator = Choice([Full(1), Full(0.5)])
    values = generator.generate((100,), rng=make_torch_generator(1))
    assert torch.equal(values.unique(), torch.tensor([0.5, 1.0]))


def test_choice_generate_dtype_of_generator_without_row_tensor() -> None:
    generator = Choice([Full(1), Full(0.5)], weights=[1.0, 0.0])
    assert generator.generate((2,)).dtype == torch.float32


def test_choice_generate_empty_batch_dtype() -> None:
    assert Choice([Full(1)]).generate((0, 2)).dtype == torch.long


def test_choice_generate_different_trailing_shapes_tensor() -> None:
    generator = Choice([Full(1.0), Shaped(Full(1.0), feature_size=3)], weights=[1.0, 0.0])
    with pytest.raises(ValueError, match=r"different trailing shapes"):
        generator.generate((2,))


def test_choice_generate_same_random_seed_tensor() -> None:
    generator = Choice([Uniform(), Normal()])
    assert torch.equal(
        generator.generate((8, 3), rng=make_torch_generator(1)),
        generator.generate((8, 3), rng=make_torch_generator(1)),
    )


def test_choice_generate_empty_size_tensor() -> None:
    with pytest.raises(ValueError, match=r"`size` has to have at least 1 dimension"):
        Choice([Uniform()]).generate(())


def test_choice_empty() -> None:
    with pytest.raises(ValueError, match=r"generators must not be empty"):
        Choice([])


def test_choice_incorrect_weights() -> None:
    with pytest.raises(ValueError, match=r"Expected 1 weights"):
        Choice([Uniform()], weights=[1.0, 1.0])


def test_choice_does_not_share_weights_tensor() -> None:
    weights = torch.tensor([1.0, 0.0])
    generator = Choice([0.0, 1.0], weights=weights)
    weights[0] = 0.0
    weights[1] = 1.0
    assert "1., 0." in repr(generator)


def test_choice_mix_tensors_and_batches() -> None:
    with pytest.raises(TypeError, match=r"cannot mix"):
        Choice([Graph({"a": 0.0}), 1.0])


def test_choice_keys() -> None:
    assert Choice([Graph({"a": 0.0}), Graph({"a": 1.0})]).keys == ("a",)


def test_choice_keys_tensors() -> None:
    assert Choice([0.0, 1.0]).keys is None


def test_choice_spec_keeps_the_common_parts() -> None:
    assert Choice([1, 1.0]).spec == Field(shape=())
