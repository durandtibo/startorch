from __future__ import annotations

import pytest

from startorch.core import Constant, Ref
from startorch.core.graph import find_reads, find_references, sort_variables
from startorch.laws import Normal, Uniform
from startorch.processes import lags, prev

#####################################
#     Tests for find_references     #
#####################################


def test_find_references() -> None:
    expr = Normal(mean="x", std=Uniform(low="y", high="x"))
    assert [ref.name for ref in find_references(expr)] == ["x", "y", "x"]


def test_find_references_ref() -> None:
    ref = Ref("x")
    assert find_references(ref) == [ref]


def test_find_references_child_classes() -> None:
    expr = prev("x") + lags("y", 2) @ Constant(2.0) + Ref("z")
    assert [ref.key for ref in find_references(expr)] == ["prev:x", "lags:2:y", "z"]


def test_find_references_deep_expression() -> None:
    expr = Ref("x")
    for _ in range(5000):
        expr = expr + 1.0
    assert [ref.name for ref in find_references(expr)] == ["x"]


def test_find_references_none() -> None:
    assert find_references(Uniform()) == []


################################
#     Tests for find_reads     #
################################


def test_find_reads_references() -> None:
    assert find_reads(Ref("x") + Ref("y") + prev("z"), {}, name="a") == ["x", "y"]


def test_find_reads_object_of_a_variable() -> None:
    u = Uniform()
    assert find_reads(u - u, {id(u): "x"}, name="y") == ["x", "x"]


def test_find_reads_deep_expression() -> None:
    expr = Ref("x")
    for _ in range(5000):
        expr = expr + 1.0
    assert find_reads(expr, {}, name="y") == ["x"]


def test_find_reads_own_object() -> None:
    u = Uniform()
    assert find_reads(u + 1, {id(u): "x"}, name="x") == []


####################################
#     Tests for sort_variables     #
####################################


def test_sort_variables() -> None:
    assert sort_variables({"y": ["x", "s"], "x": [], "s": []}) == ["x", "s", "y"]


def test_sort_variables_empty() -> None:
    assert sort_variables({}) == []


def test_sort_variables_repeated_reference() -> None:
    assert sort_variables({"y": ["x", "x"], "x": []}) == ["x", "y"]


def test_sort_variables_does_not_mutate() -> None:
    references = {"y": ["x"], "x": []}
    sort_variables(references)
    assert references == {"y": ["x"], "x": []}


def test_sort_variables_cycle() -> None:
    with pytest.raises(ValueError, match=r"cycle.*\['a', 'b'\]"):
        sort_variables({"a": ["b"], "b": ["a"], "c": []})
