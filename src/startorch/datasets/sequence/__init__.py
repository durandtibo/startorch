r"""Contain the datasets of sequence tasks: a model reads tokens or
values and has to give the answer."""

from __future__ import annotations

__all__ = [
    "adding",
    "arithmetic",
    "context_free_grammar",
    "copy",
    "function_composition",
    "in_context_function",
    "in_context_regression",
    "induction_heads",
    "key_value_recall",
    "modular_arithmetic",
    "multi_hop_recall",
    "ngram",
    "palindromes",
    "parentheses",
    "regular_grammar",
    "reverse",
    "share_vocabulary",
    "sort_task",
    "stack_operations",
    "state_tracking",
]

from startorch.datasets.sequence.adding import adding
from startorch.datasets.sequence.arithmetic import arithmetic
from startorch.datasets.sequence.composition import function_composition
from startorch.datasets.sequence.copy import copy, reverse, sort_task
from startorch.datasets.sequence.functions import in_context_function
from startorch.datasets.sequence.grammar import context_free_grammar
from startorch.datasets.sequence.in_context import in_context_regression
from startorch.datasets.sequence.induction import induction_heads
from startorch.datasets.sequence.key_value import key_value_recall
from startorch.datasets.sequence.modular import modular_arithmetic
from startorch.datasets.sequence.multi_hop import multi_hop_recall
from startorch.datasets.sequence.ngram import ngram
from startorch.datasets.sequence.palindrome import palindromes
from startorch.datasets.sequence.parentheses import parentheses
from startorch.datasets.sequence.regular import regular_grammar
from startorch.datasets.sequence.stack import stack_operations
from startorch.datasets.sequence.state_tracking import state_tracking
from startorch.datasets.sequence.vocabulary import share_vocabulary
