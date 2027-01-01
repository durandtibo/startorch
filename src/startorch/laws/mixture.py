r"""Contain the law of a mixture."""

from __future__ import annotations

__all__ = ["Mixture"]

from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_isinstance, validate_not_empty
from typing_extensions import override

from startorch.core.expr import Expr, as_expr
from startorch.core.var import Var
from startorch.laws.categorical import Categorical

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.expr import Context
    from startorch.core.stream import Stream

    Parameter = Expr | str | float | torch.Tensor | list | dict


class Mixture(Expr):
    r"""Implement the mixture of expressions: each example takes the value
    of one component.

    All the components are computed for all the examples, so the
    examples of a component do not depend on the draws of the
    components.

    Args:
        components: The expressions, at least one, of the same kind and
            event shape.
        weights: The weight of each component, non-negative with a
            positive sum. ``None`` means the same weight.
        index: The component of each example, an integer expression
            without event dimension, instead of ``weights``. Use the
            name of a ``Categorical`` variable to get the component of
            each example.

    Raises:
        TypeError: if ``components`` is not a list or a tuple, a value
            does not give an expression, or the components or the index
            have not the right kind.
        ValueError: if there is no component, both ``weights`` and
            ``index`` are given, the weights are not valid, the shapes or
            the number of categories of the index do not match, or at
            sampling if an index is not in ``[0, len(components))``.

    Example usage:

    ```pycon

    >>> from startorch.laws import Mixture
    >>> Mixture([0.0, 10.0], weights=[0.0, 1.0]).sample(3)
    tensor([10., 10., 10.])

    ```
    """

    def __init__(
        self,
        components: Sequence[Parameter],
        weights: Parameter | None = None,
        *,
        index: Parameter | None = None,
    ) -> None:
        super().__init__()
        validate_isinstance(components, (list, tuple), name="components")
        validate_not_empty(components, name="components")
        if weights is not None and index is not None:
            msg = "`weights` and `index` cannot both be given"
            raise ValueError(msg)
        self._components = tuple(as_expr(component) for component in components)
        self._index = None if index is None else as_expr(index)
        self._weights = None if weights is None else as_expr(weights)
        if self._index is not None:
            self._selector = self._index
        else:
            selector = (
                torch.ones(len(self._components), device="cpu")
                if self._weights is None
                else self._weights
            )
            self._selector = Categorical(selector)

    @property
    @override
    def inputs(self) -> dict[str, Expr]:
        return {
            "index": self._selector,
            **{str(i): component for i, component in enumerate(self._components)},
        }

    @property
    @override
    def selection(self) -> tuple[str, tuple[str, ...]]:
        return "index", tuple(str(i) for i in range(len(self._components)))

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        args = super()._get_repr_args()
        args["components"] = list(args["components"])
        return args

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        index = variables["index"]
        num_components = len(self._components)
        if index.kind != "int":
            msg = f"The index has to be an integer (received the kind {index.kind!r})"
            raise TypeError(msg)
        if index.shape != ():
            msg = f"The index cannot have event dimensions (received {index.shape})"
            raise ValueError(msg)
        if index.categories not in (None, num_components):
            msg = (
                f"The index has {index.categories} categories but there are "
                f"{num_components} components"
            )
            raise ValueError(msg)
        first, *others = [variables[str(i)] for i in range(num_components)]
        if any(var.kind != first.kind for var in others):
            msg = "The components have to be of the same kind"
            raise TypeError(msg)
        if any(var.shape != first.shape for var in others):
            shapes = [first.shape, *(var.shape for var in others)]
            msg = f"The components have to have the same event shape (received {shapes})"
            raise ValueError(msg)
        same = all(var.categories == first.categories for var in others)
        return Var(first.kind, first.shape, categories=first.categories if same else None)

    @override
    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        index = values["index"]
        num_components = len(self._components)
        if self._index is not None and ((index < 0) | (index >= num_components)).any():
            msg = f"An index has to be in [0, {num_components})"
            raise ValueError(msg)
        components = torch.stack([values[str(i)] for i in range(num_components)], dim=1)
        event = components.shape[2:]
        rows = index.reshape(-1, 1, *[1] * len(event)).expand(-1, 1, *event)
        return components.gather(1, rows).squeeze(1)
