r"""Contain the description of the values of an expression."""

from __future__ import annotations

__all__ = ["ROLES", "Kind", "Role", "Schema", "Var", "combine_kinds", "kind_of"]

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from coola.validation import validate_ge, validate_in, validate_int, validate_isinstance

from startorch.core.axes import normalize_axes
from startorch.utils.validation import validate_size

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

# the kind of a data type
Kind = Literal["float", "int", "bool"]

# the use of a variable in a task
Role = Literal["input", "target", "latent"]
ROLES: tuple[Role, ...] = ("input", "target", "latent")


@dataclass(frozen=True)
class Var:
    r"""Describe the values of an expression.

    Args:
        kind: The kind of the data type: ``'float'``, ``'int'`` or
            ``'bool'``.
        shape: The event shape, the dimensions of the value of one
            example.
        axes: The names of the axes of the values, whose shape is then
            ``(num_examples, *axes, *shape)``. One name can be given as a
            string.
        categories: The number of categories of integer values, such as
            class labels, states and tokens, or ``None``.
        random: ``True`` if the values depend on a draw: the expression
            draws or reads a random value. It is found when the graph is
            compiled, and it is not compared: two descriptions of the
            same values are equal.
        shared: ``True`` if the values do not depend on the example:
            they are the ones of a ``startorch.core.Shared``, or are
            computed from them. It is not compared.
        role: The use of a variable of a model in its task:
            ``'input'``, ``'target'``, ``'latent'`` or ``None`` if it is
            not said. It is not compared.

    Raises:
        TypeError: if ``shape`` is not a tuple or a list of integers,
            ``axes`` is not a name or a sequence of names, or
            ``categories`` is not an integer.
        ValueError: if ``kind`` is not a kind, a dimension is negative,
            the name of an axis is not an identifier,
            ``categories`` is lower than 1 or is given for values that
            are not integers.

    Example usage:

    ```pycon

    >>> from startorch.core import Var
    >>> Var("int", (), categories=3)
    Var(kind='int', shape=(), axes=(), categories=3, random=False, shared=False, role=None)

    ```
    """

    kind: Kind
    shape: tuple[int, ...] = ()
    axes: tuple[str, ...] = ()
    categories: int | None = None
    random: bool = field(default=False, compare=False)
    shared: bool = field(default=False, compare=False)
    role: Role | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        validate_in(self.kind, ("float", "int", "bool"), name="kind")
        if self.role is not None:
            validate_in(self.role, ROLES, name="role")
        validate_isinstance(self.shape, (tuple, list), name="shape")
        # the dataclass is frozen
        object.__setattr__(self, "shape", validate_size(self.shape, name="shape"))
        object.__setattr__(self, "axes", normalize_axes(self.axes))
        if self.categories is not None:
            validate_int(self.categories, name="categories")
            validate_ge(self.categories, 1, name="categories")
            if self.kind != "int":
                msg = f"Only integer values have categories (received the kind {self.kind!r})"
                raise ValueError(msg)


# the description of the values of each variable of a model
Schema = dict[str, Var]


def kind_of(dtype: torch.dtype) -> Kind:
    r"""Get the kind of a data type.

    Args:
        dtype: The data type.

    Returns:
        ``'float'`` for a floating or complex data type, ``'bool'`` for
            ``bool``, otherwise ``'int'``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.var import kind_of
    >>> kind_of(torch.int32)
    'int'

    ```
    """
    if dtype.is_floating_point or dtype.is_complex:
        return "float"
    # ``str`` avoids an import of torch in this module
    return "bool" if str(dtype) == "torch.bool" else "int"


def combine_kinds(variables: Sequence[Var]) -> Kind:
    r"""Get the kind of an elementwise operation on several inputs.

    Args:
        variables: The description of each input.

    Returns:
        The floating kind wins, then the integer one.

    Example usage:

    ```pycon

    >>> from startorch.core import Var
    >>> from startorch.core.var import combine_kinds
    >>> combine_kinds([Var("int"), Var("float")])
    'float'

    ```
    """
    kinds = {var.kind for var in variables}
    if "float" in kinds:
        return "float"
    return "int" if "int" in kinds else "bool"
