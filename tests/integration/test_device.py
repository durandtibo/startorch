r"""Test that the values are created on the device of ``rng`` with the
default floating data type."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.utils.tensor import is_cuda_available, is_mps_available

from startorch import example, random, sequence, tensor, transformer
from startorch.utils.seed import get_torch_generator

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

DEVICES = [
    pytest.param("cuda", marks=pytest.mark.skipif(not is_cuda_available(), reason="Requires CUDA")),
    pytest.param("mps", marks=pytest.mark.skipif(not is_mps_available(), reason="Requires MPS")),
]


def markov_transition() -> sequence.Markov:
    return sequence.Markov(transition=torch.ones(3, 3))


def markov_transition_and_init() -> sequence.Markov:
    return sequence.Markov(transition=torch.ones(3, 3), init=torch.ones(3))


GENERATORS = {
    "normal": (tensor.Normal, (2, 3)),
    "uniform": (tensor.Uniform, (2, 3)),
    "poisson": (lambda: tensor.Poisson(2.0), (2, 3)),
    "exponential": (lambda: tensor.Exponential(2.0), (2, 3)),
    "cauchy": (tensor.Cauchy, (2, 3)),
    "multinomial": (lambda: tensor.Multinomial(torch.ones(3)), (2, 3)),
    "choice": (lambda: tensor.Choice([0.0, 1.0]), (4, 3)),
    "eye": (tensor.Eye, (3, 3)),
    "permutation": (tensor.Permutation, (3, 3)),
    "arange": (sequence.Arange, (2, 3)),
    "wiener": (sequence.Wiener, (2, 3)),
    "markov": (markov_transition, (2, 3)),
    "markov_init": (markov_transition_and_init, (2, 3)),
}

DATASETS = {
    "blobs": lambda: example.BlobsClassification(torch.zeros(3, 2)),
    "circles": lambda: example.CirclesClassification(noise_std=0.1),
    "friedman1": lambda: example.Friedman1Regression(noise_std=0.1),
    "friedman2": lambda: example.Friedman2Regression(noise_std=0.1),
    "friedman3": lambda: example.Friedman3Regression(noise_std=0.1),
    "hypercube": lambda: example.HypercubeClassification(num_classes=3, feature_size=4),
    "linear": lambda: example.LinearRegression(weights=torch.ones(3), noise_std=0.1),
    "moons": lambda: example.MoonsClassification(noise_std=0.1),
    "sparse": lambda: example.SparseUncorrelated(noise_std=0.1),
    "swissroll": lambda: example.SwissRoll(noise_std=0.1),
    "swissroll_hole": lambda: example.SwissRoll(hole=True),
}


@pytest.fixture
def float64_default() -> Iterator[None]:
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", GENERATORS)
def test_generator_device(name: str, device: str) -> None:
    factory, size = GENERATORS[name]
    values = factory().generate(size, rng=get_torch_generator(1, device=device))
    assert values.device.type == device


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", DATASETS)
def test_dataset_device(name: str, device: str) -> None:
    data = DATASETS[name]().generate((8,), rng=get_torch_generator(1, device=device))
    assert {value.device.type for value in data.values()} == {device}


@pytest.mark.parametrize("device", DEVICES)
def test_mask_square_device(device: str) -> None:
    out = transformer.MaskSquare(1).transform(
        torch.ones(3, 3), rng=get_torch_generator(1, device=device)
    )
    assert out.device.type == "cpu"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("law", [random.exponential, random.poisson])
def test_law_parameters_on_cpu(law: Callable, device: str) -> None:
    values = law(torch.ones(4), rng=get_torch_generator(1, device=device))
    assert values.device.type == device


@pytest.mark.usefixtures("float64_default")
@pytest.mark.parametrize("name", DATASETS)
def test_dataset_default_dtype(name: str) -> None:
    data = DATASETS[name]().generate((8,), rng=get_torch_generator(1))
    assert data["feature"].dtype == torch.float64


@pytest.mark.usefixtures("float64_default")
def test_linear_regression_float32_weights() -> None:
    generator = example.LinearRegression(weights=torch.ones(3, dtype=torch.float32))
    assert generator.generate((4,))["target"].dtype == torch.float64


@pytest.mark.usefixtures("float64_default")
def test_linear_regression_integer_weights() -> None:
    generator = example.LinearRegression(weights=[1, 2])
    assert generator.generate((4,))["target"].dtype == torch.float64
