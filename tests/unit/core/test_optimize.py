from __future__ import annotations

import pytest

from startorch.core import Expr, Ref, Var
from startorch.core.optimize import find_accumulation, find_foldable, find_invariant
from startorch.core.plan import Plan, assign_paths
from startorch.laws import Normal
from startorch.ops import Cumsum
from startorch.processes import Arange


def lower_expr(expr: Expr) -> tuple[Plan, int]:
    plan = Plan()
    x = plan.add_input("x", Var("float"))
    paths: dict = {}
    assign_paths(expr, paths)
    return plan, plan.add(expr, inputs={"x": x}, paths=paths)


def foldable_types(expr: Expr) -> list[str]:
    plan, _ = lower_expr(expr)
    return [
        type(plan.nodes[i].expr).__name__
        for i in find_foldable(plan.nodes, wanted=range(len(plan.nodes)))
    ]


###################################
#     Tests for find_foldable     #
###################################


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        # the operation on constants only
        (Arange() + 1.0, ["Arange", "Constant", "Apply"]),
        # a reference and what reads it
        (Ref("x") + 1.0, ["Constant"]),
        # a law and what reads it
        (Normal() + 1.0, ["Constant", "Constant", "Constant"]),
    ],
)
def test_find_foldable(expr: Expr, expected: list[str]) -> None:
    assert foldable_types(expr) == expected


def test_find_foldable_not_wanted() -> None:
    plan, _ = lower_expr(Ref("x") + 1.0)
    assert find_foldable(plan.nodes, wanted=()) == []


def test_find_foldable_given() -> None:
    plan, index = lower_expr(Arange() + 1.0)
    assert index not in find_foldable(plan.nodes, wanted=range(len(plan.nodes)), given={index})


def test_find_foldable_reading_a_given_node() -> None:
    plan, index = lower_expr((Arange() + 1.0) * 2.0)
    added = plan.nodes[index].inputs["0"]
    assert index not in find_foldable(plan.nodes, wanted=range(len(plan.nodes)), given={added})


####################################
#     Tests for find_invariant     #
####################################


def invariant_types(expr: Expr, *, external: bool = True) -> list[str]:
    plan, _ = lower_expr(expr)
    foldable = find_foldable(plan.nodes, wanted=range(len(plan.nodes)))
    found = find_invariant(plan.nodes, external=[0] if external else [], foldable=foldable)
    return [type(plan.nodes[i].expr).__name__ for i in found]


def test_find_invariant() -> None:
    assert invariant_types(Normal(mean=Ref("x")) + 1.0) == ["Normal", "Apply"]


def test_find_invariant_reading_the_past() -> None:
    # "x" is not external: it is the past
    assert invariant_types(Normal(mean=Ref("x")) + 1.0, external=False) == []


def test_find_invariant_operation_on_an_axis() -> None:
    assert invariant_types(Cumsum()(Normal(axes="time"))) == []


def test_find_invariant_input_of_several_dimensions() -> None:
    assert invariant_types(Normal(shape=(2, 2)) * 2.0) == ["Normal"]


#######################################
#     Tests for find_accumulation     #
#######################################


def accumulation(expr: Expr) -> tuple[str, list[str]] | None:
    plan = Plan()
    inputs = {name: plan.add_input(name, Var("float")) for name in ("x", "a", "b")}
    paths: dict = {}
    assign_paths(expr, paths)
    index = plan.add(expr, inputs=inputs, paths=paths)
    found = find_accumulation(
        plan.nodes, output=index, previous=inputs["x"], known={inputs["a"], inputs["b"]}
    )
    if found is None:
        return None
    names = {i: name for name, i in inputs.items()}
    return found[0], [names[i] for i in found[1]]


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (Ref("x") + Ref("a"), ("add", ["a"])),
        (Ref("a") + Ref("x"), ("add", ["a"])),
        (Ref("x") + Ref("a") + Ref("b"), ("add", ["b", "a"])),
        (Ref("x") * Ref("a"), ("mul", ["a"])),
        # the previous value twice
        (Ref("x") + Ref("x"), None),
        # the variable does not read its previous value
        (Ref("a") + Ref("b"), None),
        # a sum and a product
        (Ref("x") * Ref("a") + Ref("b"), None),
        # not a sum or a product
        (Ref("x") - Ref("a"), None),
    ],
)
def test_find_accumulation(expr: Expr, expected: tuple[str, list[str]] | None) -> None:
    assert accumulation(expr) == expected


def test_find_accumulation_of_the_previous_value_itself() -> None:
    plan = Plan()
    x = plan.add_input("x", Var("float"))
    assert find_accumulation(plan.nodes, output=x, previous=x, known=()) is None


def test_find_accumulation_of_an_operation_on_an_axis() -> None:
    assert accumulation(Cumsum()(Normal(axes="time"))) is None
