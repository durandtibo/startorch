r"""Benchmarks for the sampling time of the laws, temporal expressions
and datasets.

The cases are the ones of the contract tests, which fail when a public
class has no case, so a new class is benchmarked without any change here.
Run the benchmarks with:

inv test.benchmark
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.random import make_torch_generator
from coola.utils.tensor import is_cuda_available, is_mps_available

from startorch import laws
from startorch.core import Model
from startorch.datasets import catalogue
from tests.integration.test_contract import CASES, sizes_of

if TYPE_CHECKING:
    from pytest_benchmark.fixture import BenchmarkFixture

NUM_EXAMPLES = 64
DATASETS = catalogue()
# The models measured on the accelerators, where a synchronisation with
# the device can cost more than the sampling.
DEVICE_MODELS = {
    "normal": Model({"x": laws.Normal(shape=(256,))}),
    "uniform": Model({"x": laws.Uniform(shape=(256,))}),
    "add": Model({"x": laws.Normal(shape=(256,)) + laws.Normal(shape=(256,))}),
}
DEVICES = [
    pytest.param("cuda", marks=pytest.mark.skipif(not is_cuda_available(), reason="no CUDA")),
    pytest.param("mps", marks=pytest.mark.skipif(not is_mps_available(), reason="no MPS")),
]


@pytest.mark.parametrize("name", CASES)
def test_sampling_benchmark(benchmark: BenchmarkFixture, name: str) -> None:
    model = CASES[name]()
    rng = make_torch_generator(1)
    benchmark(model.sample, NUM_EXAMPLES, sizes=sizes_of(model), rng=rng)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", DEVICE_MODELS)
def test_device_sampling_benchmark(benchmark: BenchmarkFixture, name: str, device: str) -> None:
    model = DEVICE_MODELS[name]
    rng = make_torch_generator(1, device=device)
    synchronize = torch.cuda.synchronize if device == "cuda" else torch.mps.synchronize

    def run() -> None:
        model.sample(NUM_EXAMPLES, rng=rng, device=device)
        synchronize()

    benchmark(run)


@pytest.mark.parametrize("name", DATASETS)
def test_dataset_budget(benchmark: BenchmarkFixture, name: str) -> None:
    info = DATASETS[name]
    model = info.model()
    rng = make_torch_generator(1)
    benchmark.pedantic(
        model.sample,
        args=(NUM_EXAMPLES,),
        kwargs={"sizes": info.sizes(model), "rng": rng},
        rounds=7,
        warmup_rounds=1,
    )
    # the best round, as a shared machine only makes a run slower
    assert benchmark.stats.stats.min * 1000 <= info.metadata.budget_ms
