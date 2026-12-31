r"""Benchmarks for the generation time of the generators.

The generators and their configurations are the cases of the smoke
tests, which fail when a public class has no case, so a new generator is
benchmarked without any change here. Run the benchmarks with:

inv test.benchmark
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.random import make_torch_generator
from coola.utils.tensor import is_cuda_available, is_mps_available

from startorch import compose, op, tensor
from tests.integration.test_smoke import EXAMPLE_GENERATORS, TENSOR_GENERATORS, make

if TYPE_CHECKING:
    from pytest_benchmark.fixture import BenchmarkFixture

SIZE = (64, 256)  # (batch_size, seq_len)
# The generators that only support some sizes.
SIZES = {
    "tensor.Eye": (256, 256),
    "tensor.Permutation": (256, 256),
    "compose.Vanilla": (4, 8),
}
# The generators measured on the accelerators, where a synchronisation with
# the device can cost more than the sampling.
# They are not truncated: MPS does not support the ``float64`` of the truncation.
DEVICE_GENERATORS = {
    "normal": tensor.Normal(),
    "uniform": tensor.Uniform(),
    "map": compose.Map(op.Add(), [tensor.Normal()] * 4),
}
DEVICES = [
    pytest.param("cuda", marks=pytest.mark.skipif(not is_cuda_available(), reason="no CUDA")),
    pytest.param("mps", marks=pytest.mark.skipif(not is_mps_available(), reason="no MPS")),
]


@pytest.mark.parametrize("name", TENSOR_GENERATORS)
def test_tensor_generator_benchmark(benchmark: BenchmarkFixture, name: str) -> None:
    generator = make(TENSOR_GENERATORS, name)
    rng = make_torch_generator(1)
    benchmark(generator.generate, SIZES.get(name, SIZE), rng=rng)


@pytest.mark.parametrize("name", EXAMPLE_GENERATORS)
def test_example_generator_benchmark(benchmark: BenchmarkFixture, name: str) -> None:
    generator = make(EXAMPLE_GENERATORS, name)
    rng = make_torch_generator(1)
    benchmark(generator.generate, SIZES.get(name, SIZE), rng=rng)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", DEVICE_GENERATORS)
def test_device_generator_benchmark(benchmark: BenchmarkFixture, name: str, device: str) -> None:
    generator = DEVICE_GENERATORS[name]
    rng = make_torch_generator(1, device=device)
    synchronize = torch.cuda.synchronize if device == "cuda" else torch.mps.synchronize

    def run() -> None:
        generator.generate(SIZE, rng=rng)
        synchronize()

    benchmark(run)
