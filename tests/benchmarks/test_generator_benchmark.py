r"""Benchmarks for the generation time of the generators.

The generators and their configurations are the cases of the smoke
tests, which fail when a public class has no case, so a new generator is
benchmarked without any change here. Run the benchmarks with:

inv test.benchmark
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from coola.random import make_torch_generator

from tests.integration.test_smoke import EXAMPLE_GENERATORS, TENSOR_GENERATORS, make

if TYPE_CHECKING:
    from pytest_benchmark.fixture import BenchmarkFixture

SIZE = (64, 256)  # (batch_size, seq_len)
# The generators that only support some sizes.
SIZES = {
    "tensor.Eye": (256, 256),
    "tensor.Permutation": (256, 256),
    "tensor.Vanilla": (4, 8),
    "example.Vanilla": (4, 8),
}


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
