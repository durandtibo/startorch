r"""Contain the datasets whose examples are sampled from a model."""

from __future__ import annotations

__all__ = ["Dataset", "IterableDataset", "write_shards"]

from startorch.data.dataset import Dataset, IterableDataset
from startorch.data.shards import write_shards
