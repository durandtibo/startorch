r"""Test that building, sampling, printing and configuring an expression
of any depth do not use one Python call per level."""

from __future__ import annotations

import sys

import pytest
import torch

from startorch import Model, laws, processes
from startorch.core import Expr
from startorch.processes import prev

DEPTH = 10_000


@pytest.fixture(scope="module")
def chain() -> Expr:
    expr = laws.Uniform()
    for _ in range(DEPTH):
        expr = expr + 1.0
    return expr


def test_depth_is_greater_than_the_recursion_limit() -> None:
    assert sys.getrecursionlimit() < DEPTH


def test_sample_deep_expression(chain: Expr) -> None:
    assert chain.sample(2, rng=1).shape == (2,)


def test_sample_deep_model(chain: Expr) -> None:
    value = Model({"x": chain}).sample(2, rng=1)["x"]
    assert torch.all((value >= DEPTH) & (value < DEPTH + 1))


def test_repr_deep_expression(chain: Expr) -> None:
    assert repr(chain).count("(op): Add()") == DEPTH


def test_config_deep_expression(chain: Expr) -> None:
    rebuilt = Expr.resolve(chain.to_config())
    assert torch.equal(rebuilt.sample(2, rng=1), chain.sample(2, rng=1))


def test_sample_deep_chain_of_laws() -> None:
    expr = laws.Normal()
    for _ in range(2000):
        expr = laws.Normal(mean=expr)
    assert expr.sample(1, rng=1).shape == (1,)


def test_sample_deep_step_of_a_scan() -> None:
    step = prev("x")
    for _ in range(DEPTH):
        step = step + 1.0
    scan = processes.Scan(init={"x": 0.0}, step={"x": step}, output="x")
    assert scan.sample(1, sizes={"time": 1}).tolist() == [[DEPTH]]
