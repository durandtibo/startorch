r"""Contain the datasets whose examples are sampled from a model."""

from __future__ import annotations

__all__ = [
    "BenchmarkTask",
    "Dataset",
    "IterableDataset",
    "benchmark_suite",
    "write_shards",
]

from startorch.data.benchmark import BenchmarkTask, benchmark_suite
from startorch.data.dataset import Dataset, IterableDataset
from startorch.data.shards import write_shards
