r"""Contain the datasets of sequence tasks: a model reads tokens or
values and has to give the answer."""

from __future__ import annotations

__all__ = [
    "Adding",
    "Arithmetic",
    "ContextFreeGrammar",
    "Copy",
    "FunctionComposition",
    "InContextRegression",
    "InductionHeads",
    "KeyValueRecall",
    "ModularArithmetic",
    "MultiHopRecall",
    "NGram",
    "Palindromes",
    "Parentheses",
    "RegularGrammar",
    "Reverse",
    "SortTask",
    "StackOperations",
    "StateTracking",
]

from startorch.datasets.sequence.adding import Adding
from startorch.datasets.sequence.arithmetic import Arithmetic
from startorch.datasets.sequence.composition import FunctionComposition
from startorch.datasets.sequence.copy import Copy, Reverse, SortTask
from startorch.datasets.sequence.grammar import ContextFreeGrammar
from startorch.datasets.sequence.in_context import InContextRegression
from startorch.datasets.sequence.induction import InductionHeads
from startorch.datasets.sequence.key_value import KeyValueRecall
from startorch.datasets.sequence.modular import ModularArithmetic
from startorch.datasets.sequence.multi_hop import MultiHopRecall
from startorch.datasets.sequence.ngram import NGram
from startorch.datasets.sequence.palindrome import Palindromes
from startorch.datasets.sequence.parentheses import Parentheses
from startorch.datasets.sequence.regular import RegularGrammar
from startorch.datasets.sequence.stack import StackOperations
from startorch.datasets.sequence.state_tracking import StateTracking
