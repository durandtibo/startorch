from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from startorch.utils.recursion import gather_calls, run_recursion

if TYPE_CHECKING:
    from startorch.utils.recursion import Call


def depth(n: int) -> Call:
    return 0 if n == 0 else 1 + (yield depth(n - 1))


def leaves(value: object, found: list) -> Call:
    if not isinstance(value, list):
        found.append(value)
        return value
    return (yield gather_calls(leaves(item, found) for item in value))


def fail(n: int) -> Call:
    if n == 0:
        msg = "bottom reached"
        raise ValueError(msg)
    yield fail(n - 1)


##################################
#     Tests for gather_calls     #
##################################


@pytest.mark.parametrize("n", [0, 1, 3])
def test_gather_calls(n: int) -> None:
    assert run_recursion(gather_calls(depth(i) for i in range(n))) == list(range(n))


###################################
#     Tests for run_recursion     #
###################################


@pytest.mark.parametrize("n", [0, 1, 10_000])
def test_run_recursion_depth(n: int) -> None:
    assert run_recursion(depth(n)) == n


def test_run_recursion_returns_the_results_of_the_calls() -> None:
    assert run_recursion(leaves([1, [2, [3]], 4], [])) == [1, [2, [3]], 4]


def test_run_recursion_order_of_the_calls() -> None:
    found: list = []
    run_recursion(leaves([1, [2, [3]], 4], found))
    assert found == [1, 2, 3, 4]


def test_run_recursion_error() -> None:
    with pytest.raises(ValueError, match=r"bottom reached"):
        run_recursion(fail(10_000))
