r"""Contain the description of the values of an expression."""

from __future__ import annotations

__all__ = ["Kind", "Schema", "Var"]

from dataclasses import dataclass
from typing import Literal

from coola.validation import validate_ge, validate_in, validate_int, validate_isinstance

from startorch.utils.validation import validate_size

# the kind of a data type
Kind = Literal["float", "int", "bool"]


@dataclass(frozen=True)
class Var:
    r"""Describe the values of an expression.

    Args:
        kind: The kind of the data type: ``'float'``, ``'int'`` or
            ``'bool'``.
        shape: The event shape, the dimensions of the value of one
            example.
        time: ``True`` if the values have a time axis: their shape is
            then ``(num_examples, length, *shape)``.
        categories: The number of categories of integer values, such as
            class labels, states and tokens, or ``None``.

    Raises:
        TypeError: if ``shape`` is not a tuple or a list of integers,
            ``time`` is not a ``bool`` or ``categories`` is not an
            integer.
        ValueError: if ``kind`` is not a kind, a dimension is negative,
            ``categories`` is lower than 1 or is given for values that
            are not integers.

    Example usage:

    ```pycon

    >>> from startorch.core import Var
    >>> Var("int", (), categories=3)
    Var(kind='int', shape=(), time=False, categories=3)

    ```
    """

    kind: Kind
    shape: tuple[int, ...] = ()
    time: bool = False
    categories: int | None = None

    def __post_init__(self) -> None:
        validate_in(self.kind, ("float", "int", "bool"), name="kind")
        validate_isinstance(self.shape, (tuple, list), name="shape")
        # the dataclass is frozen
        object.__setattr__(self, "shape", validate_size(self.shape, name="shape"))
        validate_isinstance(self.time, bool, name="time")
        if self.categories is not None:
            validate_int(self.categories, name="categories")
            validate_ge(self.categories, 1, name="categories")
            if self.kind != "int":
                msg = f"Only integer values have categories (received the kind {self.kind!r})"
                raise ValueError(msg)


# the description of the values of each variable of a model
Schema = dict[str, Var]
