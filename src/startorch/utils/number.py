r"""Contain utility functions for numbers."""

from __future__ import annotations

__all__ = ["to_python_number"]

import numbers


def to_python_number(value: float) -> int | float:
    r"""Convert a real number to a Python number.

    A NumPy scalar cannot be written in a configuration.

    Args:
        value: A real number.

    Returns:
        An ``int`` if ``value`` is an integer, otherwise a ``float``.

    Example usage:

    ```pycon

    >>> from fractions import Fraction
    >>> from startorch.utils.number import to_python_number
    >>> to_python_number(Fraction(1, 2))
    0.5

    ```
    """
    return int(value) if isinstance(value, numbers.Integral) else float(value)
