r"""Contain the transformers of batches of examples."""

from __future__ import annotations

__all__ = [
    "COMBINE_OPS",
    "Apply",
    "Combine",
    "Identity",
    "Remove",
    "Select",
    "Sequential",
]

from startorch.transformer.example.apply import Apply
from startorch.transformer.example.combine import COMBINE_OPS, Combine
from startorch.transformer.example.identity import Identity
from startorch.transformer.example.selection import Remove, Select
from startorch.transformer.example.sequential import Sequential
