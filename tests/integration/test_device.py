r"""Test that the values are created on the device of ``rng`` with the
default floating data type."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.random import make_torch_generator
from coola.utils.tensor import is_cuda_available, is_mps_available

from startorch import compose, example, op, random, sequence, tensor
from startorch.transformer import (
    AdditiveNoise,
    BlockMissing,
    Drift,
    LabelNoise,
    MissingValues,
    Outliers,
    Quantize,
)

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
    "choice": (lambda: compose.Choice([0.0, 1.0]), (4, 3)),
    "eye": (tensor.Eye, (3, 3)),
    "permutation": (tensor.Permutation, (3, 3)),
    "arange": (sequence.Arange, (2, 3)),
    "wiener": (sequence.Wiener, (2, 3)),
    "markov": (markov_transition, (2, 3)),
    "markov_init": (markov_transition_and_init, (2, 3)),
}

DATASETS = {
    "blobs": lambda: example.tabular.BlobsClassification(torch.zeros(3, 2)),
    "circles": lambda: example.tabular.CirclesClassification(noise_std=0.1),
    "friedman1": lambda: example.tabular.Friedman1Regression(noise_std=0.1),
    "friedman2": lambda: example.tabular.Friedman2Regression(noise_std=0.1),
    "friedman3": lambda: example.tabular.Friedman3Regression(noise_std=0.1),
    "hypercube": lambda: example.tabular.HypercubeClassification(num_classes=3, feature_size=4),
    "linear": lambda: example.tabular.LinearRegression(weights=torch.ones(3), noise_std=0.1),
    "moons": lambda: example.tabular.MoonsClassification(noise_std=0.1),
    "sparse": lambda: example.tabular.SparseUncorrelated(noise_std=0.1),
    "swissroll": lambda: example.tabular.SwissRoll(noise_std=0.1),
    "swissroll_hole": lambda: example.tabular.SwissRoll(hole=True),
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
    values = factory().generate(size, rng=make_torch_generator(1, device=device))
    assert values.device.type == device


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", DATASETS)
def test_dataset_device(name: str, device: str) -> None:
    data = DATASETS[name]().generate((8,), rng=make_torch_generator(1, device=device))
    assert {value.device.type for value in data.values()} == {device}


@pytest.mark.parametrize("device", DEVICES)
def test_mask_square_device(device: str) -> None:
    out = op.MaskSquare(1).apply(torch.ones(3, 3), rng=make_torch_generator(1, device=device))
    assert out.device.type == "cpu"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("law", [random.exponential, random.poisson])
def test_law_parameters_on_cpu(law: Callable, device: str) -> None:
    values = law(torch.ones(4), rng=make_torch_generator(1, device=device))
    assert values.device.type == device


@pytest.mark.usefixtures("float64_default")
@pytest.mark.parametrize("name", DATASETS)
def test_dataset_default_dtype(name: str) -> None:
    data = DATASETS[name]().generate((8,), rng=make_torch_generator(1))
    assert data["feature"].dtype == torch.float64


@pytest.mark.usefixtures("float64_default")
def test_linear_regression_float32_weights() -> None:
    generator = example.tabular.LinearRegression(weights=torch.ones(3, dtype=torch.float32))
    assert generator.generate((4,))["target"].dtype == torch.float64


@pytest.mark.usefixtures("float64_default")
def test_linear_regression_integer_weights() -> None:
    generator = example.tabular.LinearRegression(weights=[1, 2])
    assert generator.generate((4,))["target"].dtype == torch.float64


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "sample",
    [
        lambda x, rng: random.uniform(x, x + 1, rng=rng),
        lambda x, rng: random.cauchy(x, x + 1, rng=rng),
        lambda x, rng: random.normal(x, x + 1, rng=rng),
        lambda x, rng: random.exponential(x + 1, rng=rng),
        lambda x, rng: random.log_normal(x, x + 1, rng=rng),
        lambda x, rng: random.poisson(x + 1, rng=rng),
    ],
)
def test_random_function_parameters_on_another_device(
    device: str, sample: Callable[[torch.Tensor, torch.Generator], torch.Tensor]
) -> None:
    out = sample(torch.zeros(3), make_torch_generator(1, device=device))
    assert out.device.type == device


CORRUPTIONS = {
    "outliers": lambda: Outliers("x", rate=0.5, scale=2.0),
    "additive_noise": lambda: AdditiveNoise("x", tensor.Normal()),
    "quantize": lambda: Quantize("x", step=0.5),
    "drift": lambda: Drift("x", tensor.Normal()),
    "missing_values": lambda: MissingValues("x", rate=0.5),
    "block_missing": lambda: BlockMissing("x", num_blocks=2, length=2),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rng_device", [None, "cpu", "same"])
@pytest.mark.parametrize("name", CORRUPTIONS)
def test_corruption_keeps_the_device_of_its_input(
    name: str, device: str, rng_device: str | None
) -> None:
    data = {"x": torch.ones(4, 8, device=device)}
    rng = None
    if rng_device is not None:
        rng = make_torch_generator(1, device=device if rng_device == "same" else rng_device)
    out = CORRUPTIONS[name]().transform(data, rng=rng)
    assert {value.device.type for value in out.values()} == {device}


@pytest.mark.parametrize("device", DEVICES)
def test_label_noise_keeps_the_device_of_its_input(device: str) -> None:
    data = {"y": torch.zeros(8, dtype=torch.long, device=device)}
    out = LabelNoise("y", num_classes=3, rate=0.5).transform(
        data, rng=make_torch_generator(1, device="cpu")
    )
    assert {value.device.type for value in out.values()} == {device}
