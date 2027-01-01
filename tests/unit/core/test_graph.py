from __future__ import annotations

import pytest

from startorch.core import Constant, Ref
from startorch.core.graph import (
    _has_places,
    _mark_random,
    check_one_value,
    find_reads,
    find_references,
    is_random,
    sort_variables,
)
from startorch.laws import Normal, Uniform
from startorch.processes import Scan, lags, prev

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


###############################
#     Tests for is_random     #
###############################


@pytest.mark.parametrize(
    "expr", [Uniform(), Uniform() + 1.0, Normal(mean=Uniform()), 1.0 - Normal()]
)
def test_is_random_true(expr: object) -> None:
    assert is_random(expr)


@pytest.mark.parametrize("expr", [Constant(1.0), Ref("x"), Ref("x") + 1.0])
def test_is_random_false(expr: object) -> None:
    assert not is_random(expr)


##################################
#     Tests for _mark_random     #
##################################


def test_mark_random() -> None:
    constant, law = Constant(1.0), Uniform()
    found: dict = {}
    _mark_random(law + constant, found)
    assert (found[id(constant)], found[id(law)]) == (False, True)


def test_mark_random_keeps_the_known_expressions() -> None:
    expr = Constant(1.0)
    found = {id(expr): True}
    _mark_random(expr, found)
    assert found == {id(expr): True}


#####################################
#     Tests for check_one_value     #
#####################################


def test_check_one_value_used_twice_in_one_place() -> None:
    u = Uniform()
    check_one_value([("a", u - u), ("a", u)])


def test_check_one_value_deterministic_object_in_two_places() -> None:
    expr = Constant(1.0) + 1.0
    check_one_value([("a", expr), ("b", expr)])


def test_check_one_value_random_object_in_two_places() -> None:
    u = Uniform()
    with pytest.raises(ValueError, match=r"random Uniform object is used in a and in b"):
        check_one_value([("a", u), ("b", u + 1.0)])


def test_check_one_value_random_input_of_a_step() -> None:
    u = Uniform()
    scan = Scan(init={"x": u}, step={"x": prev("x") + u}, output="x")
    with pytest.raises(ValueError, match=r"used in a and in the step of a Scan"):
        check_one_value([("a", scan)])


def test_check_one_value_two_recurrences() -> None:
    law = Normal()
    first = Scan(init={"x": 0.0}, step={"x": prev("x") + law}, output="x")
    second = Scan(init={"x": 0.0}, step={"x": prev("x") + law}, output="x")
    with pytest.raises(ValueError, match=r"cannot be one value"):
        check_one_value([("a", first + second)])


###############################
#     Tests for _has_places   #
###############################


def test_has_places_true() -> None:
    scan = Scan(init={"x": 0.0}, step={"x": prev("x") + 1.0}, output="x")
    assert _has_places([scan + 1.0])


def test_has_places_false() -> None:
    assert not _has_places([Uniform() + 1.0, Constant(1.0)])
