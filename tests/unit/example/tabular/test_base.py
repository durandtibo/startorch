from __future__ import annotations

from typing import ClassVar
from unittest.mock import patch

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator
from typing_extensions import override

from startorch.core import Field, Stream
from startorch.example.tabular import FlatExampleGenerator
from startorch.example.tabular.base import NoisyRegression

##########################################
#     Tests for FlatExampleGenerator     #
##########################################


class Count(FlatExampleGenerator):
    spec: ClassVar[dict[str, Field]] = {"a": Field(), "b": Field()}

    @override
    def _generate_flat(
        self,
        num_examples: int,
        *,
        stream: Stream,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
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
    data = {"a": torch.zeros(6), "b": torch.zeros(6)}
    with patch.object(Count, "_generate_flat", return_value=data) as generate:
        Count().generate((2, 3), rng=rng)
    generate.assert_called_once_with(
        6, stream=Stream.from_rng(make_torch_generator(1)), device=torch.device("cpu")
    )


def test_flat_example_generator_abstract() -> None:
    with pytest.raises(TypeError, match=r"abstract"):
        FlatExampleGenerator()


#####################################
#     Tests for NoisyRegression     #
#####################################


class Zeros(NoisyRegression):
    def __init__(self, feature_size: int = 2, noise_std: float = 0.0) -> None:
        super().__init__(feature_size=feature_size, noise_std=noise_std, min_feature_size=2)

    @override
    def _make_data(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
