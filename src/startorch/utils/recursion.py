r"""Contain the function that runs a recursive function without the
recursion limit of Python."""

from __future__ import annotations

__all__ = ["gather_calls", "run_recursion"]

from collections.abc import Generator, Iterable
from typing import Any

# a recursive call written as a generator: it yields the calls that it makes,
# receives their results and returns its own
Call = Generator["Call", Any, Any]


def gather_calls(calls: Iterable[Call]) -> Call:
    r"""Make several recursive calls, in order.

    A comprehension cannot ``yield``, so this replaces
    ``[visit(item) for item in items]`` with
    ``yield gather_calls(visit(item) for item in items)``.

    Args:
        calls: The calls.

    Returns:
        The call that gives the list of their results.

    Example usage:

    ```pycon

    >>> from startorch.utils.recursion import gather_calls, run_recursion
    >>> def double(x):
    ...     yield from ()
    ...     return 2 * x
    ...
    >>> run_recursion(gather_calls(double(x) for x in [1, 2]))
    [2, 4]

    ```
    """
    results = []
    for call in calls:
        result = yield call
        results.append(result)
    return results


def run_recursion(call: Call) -> Any:
    r"""Run a recursive function written as a generator, with a stack
    of calls instead of the stack of Python, so the depth of the
    recursion has no limit.

    A recursive call ``value = visit(child)`` is written
    ``value = yield visit(child)``, and ``return`` is unchanged.

    Args:
        call: The generator of the first call.

    Returns:
        The value that the first call returns.

    Raises:
        Exception: the exception raised by a call. It is not raised
            in the calls that made it, so they cannot catch it.

    Example usage:

    ```pycon

    >>> from startorch.utils.recursion import run_recursion
    >>> def depth(n):
    ...     return 0 if n == 0 else 1 + (yield depth(n - 1))
    ...
    >>> run_recursion(depth(10_000))
    10000

    ```
    """
    stack = [call]
    value = None
    while stack:
        try:
            child = stack[-1].send(value)
        except StopIteration as stop:
            stack.pop()
            value = stop.value
        else:
            stack.append(child)
            value = None
    return value
