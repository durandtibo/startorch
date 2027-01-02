from __future__ import annotations

import pytest

from startorch.core import Expr, Ref, Var
from startorch.core.optimize import find_foldable
from startorch.core.plan import Plan, assign_paths
from startorch.laws import Normal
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
