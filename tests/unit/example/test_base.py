from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from coola.equality import objects_are_equal
from coola.factory.config import OBJECT_TARGET
from coola.random import make_torch_generator

from startorch.example import ExampleGenerator, FlatExampleGenerator, SwissRoll
from startorch.example.base import NoisyRegression

######################################
#     Tests for ExampleGenerator     #
######################################


def test_example_generator_resolve_dict() -> None:
    generator = ExampleGenerator.resolve({OBJECT_TARGET: "startorch.example.SwissRoll"})
    assert isinstance(generator, SwissRoll)


class Echo(ExampleGenerator):
    _min_ndim = 1

    def _generate(
        self,
        size: tuple[int, ...],
        *,
        rng: torch.Generator | None,
    ) -> dict[str, torch.Tensor]:
        del rng  # unused: part of the signature of the base class
        return {"a": torch.zeros(size)}


def test_example_generator_generate() -> None:
    assert objects_are_equal(Echo().generate([2, 3]), {"a": torch.zeros(2, 3)})


def test_example_generator_generate_passes_checked_size_and_rng() -> None:
    rng = make_torch_generator(1)
    with patch.object(Echo, "_generate", return_value={}) as generate:
        Echo().generate([2, 3], rng=rng)
    generate.assert_called_once_with((2, 3), rng=rng)


def test_example_generator_generate_negative_size() -> None:
    with pytest.raises(ValueError, match=r"non-negative"):
        Echo().generate((2, -1))


def test_example_generator_generate_not_enough_dimensions() -> None:
    with pytest.raises(ValueError, match=r"at least 1 dimension"):
        Echo().generate(())


def test_example_generator_abstract() -> None:
    with pytest.raises(TypeError, match=r"abstract"):
        ExampleGenerator()


##########################################
#     Tests for FlatExampleGenerator     #
##########################################


class Count(FlatExampleGenerator):
    def _generate_flat(
        self,
        num_examples: int,
        *,
        rng: torch.Generator | None,
    ) -> dict[str, torch.Tensor]:
        del rng  # unused: part of the signature of the base class
        return {"a": torch.arange(num_examples), "b": torch.zeros(num_examples, 2)}


def test_flat_example_generator_generate() -> None:
    assert objects_are_equal(
        Count().generate((2, 3)),
        {"a": torch.tensor([[0, 1, 2], [3, 4, 5]]), "b": torch.zeros(2, 3, 2)},
    )


@pytest.mark.parametrize("size", [(0,), (2, 0), (0, 3)])
def test_flat_example_generator_generate_empty(size: tuple[int, ...]) -> None:
    assert Count().generate(size)["b"].shape == (*size, 2)


def test_flat_example_generator_passes_rng() -> None:
    rng = make_torch_generator(1)
    with patch.object(Count, "_generate_flat", return_value={}) as generate:
        Count().generate((2, 3), rng=rng)
    generate.assert_called_once_with(6, rng=rng)


def test_flat_example_generator_abstract() -> None:
    with pytest.raises(TypeError, match=r"abstract"):
        FlatExampleGenerator()


#####################################
#     Tests for NoisyRegression     #
#####################################


class Zeros(NoisyRegression):
    def __init__(self, feature_size: int = 2, noise_std: float = 0.0) -> None:
        super().__init__(feature_size=feature_size, noise_std=noise_std, min_feature_size=2)

    def _make_data(
        self, num_examples: int, *, rng: torch.Generator | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del rng  # unused: part of the signature of the base class
        return torch.zeros(num_examples, self._feature_size), torch.zeros(num_examples)


def test_noisy_regression_generate() -> None:
    assert objects_are_equal(
        Zeros().generate((3,)), {"target": torch.zeros(3), "feature": torch.zeros(3, 2)}
    )


def test_noisy_regression_adds_noise_to_the_targets() -> None:
    assert torch.all(
        Zeros(noise_std=1.0).generate((3,), rng=make_torch_generator(1))["target"] != 0
    )


def test_noisy_regression_feature_size_too_small() -> None:
    with pytest.raises(ValueError, match=r"feature_size must be greater than or equal to 2"):
        Zeros(feature_size=1)
