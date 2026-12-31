r"""Contain the generators of sequence tasks: a model reads tokens or
values and has to give the answer."""

from __future__ import annotations

__all__ = [
    "Adding",
    "Arithmetic",
    "Copy",
    "KeyValueRecall",
    "NGram",
    "Parentheses",
    "Reverse",
    "SortTask",
]

from startorch.example.task.adding import Adding
from startorch.example.task.arithmetic import Arithmetic
from startorch.example.task.copy import Copy, Reverse, SortTask
from startorch.example.task.key_value import KeyValueRecall
from startorch.example.task.ngram import NGram
from startorch.example.task.parentheses import Parentheses
