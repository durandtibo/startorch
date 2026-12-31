r"""Contain the expressions that combine time series."""

from __future__ import annotations

__all__ = ["Periodic", "SegmentIndex", "Segments"]

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_ge, validate_int, validate_isinstance
from typing_extensions import override

from startorch.core.expr import Expr, as_expr, unwrap
from startorch.core.var import Var
from startorch.laws import Mixture
from startorch.utils.periodic import repeat_to_length

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.expr import Context
    from startorch.core.stream import Stream
    from startorch.laws.mixture import Parameter


class Periodic(Expr):
    r"""Implement a periodic time series: ``period`` steps of an
    expression are repeated.

    Args:
        value: The expression of one period, with a time axis. If it
            is a variable with a time axis, its first ``period`` steps
            are repeated.
        period: The number of steps of a period, at least 1.

    Raises:
        TypeError: if ``value`` does not give an expression or ``period``
            is not an integer.
        ValueError: if ``value`` has no time axis or ``period`` is lower
            than 1.

    Example usage:

    ```pycon

    >>> from startorch.temporal import Arange, Periodic
    >>> Periodic(Arange(), period=3).sample(1, length=7)
    tensor([[0, 1, 2, 0, 1, 2, 0]])

    ```
    """

    def __init__(self, value: Expr | str | dict, period: int) -> None:
        super().__init__()
        self._value = as_expr(value)
        validate_int(period, name="period")
        validate_ge(period, 1, name="period")
        self._period = int(period)

    @property
    @override
    def inputs(self) -> dict[str, Expr]:
        return {"value": self._value}

    @override
    def input_context(self, context: Context) -> Context:
        return replace(context, length=self._period, mask=None)

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        var = variables["value"]
        if not var.time:
            msg = "Periodic needs a time axis, but its input has none"
            raise ValueError(msg)
        return var

    @override
    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        msg = "Periodic has a time axis: it is computed with compute_over_time"
        raise ValueError(msg)

    @override
    def compute_over_time(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        if context.length is None:
            msg = "`length` is required: a value has a time axis"
            raise ValueError(msg)
        return repeat_to_length(values["value"][:, : self._period], context.length)


class SegmentIndex(Expr):
    r"""Implement the index of the segment of each step, for segments
    separated by change points.

    Args:
        changepoints: The first step of each segment after the first one,
            in increasing order: integers or integer expressions without
            time axis, drawn for each example.

    Raises:
        TypeError: if ``changepoints`` is not a list or a tuple, or a
            value is not an integer expression.
        ValueError: if a change point has dimensions, or at sampling if
            the change points of an example decrease or are not in
            ``[0, length]``.

    Example usage:

    ```pycon

    >>> from startorch.temporal import SegmentIndex
    >>> SegmentIndex([2, 4]).sample(1, length=6)
    tensor([[0, 0, 1, 1, 2, 2]])

    ```
    """

    def __init__(self, changepoints: Sequence[object]) -> None:
        super().__init__()
        validate_isinstance(changepoints, (list, tuple), name="changepoints")
        self._changepoints = tuple(as_expr(value) for value in changepoints)

    @property
    @override
    def inputs(self) -> dict[str, Expr]:
        return {str(i): value for i, value in enumerate(self._changepoints)}

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {"changepoints": unwrap(list(self._changepoints))}

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        for var in variables.values():
            if var.kind != "int":
                msg = f"A change point has to be an integer (received the kind {var.kind!r})"
                raise TypeError(msg)
            if var.shape != () or var.time:
                msg = "A change point has to be one integer for each example"
                raise ValueError(msg)
        return Var("int", time=True, categories=len(self._changepoints) + 1)

    @override
    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        msg = "SegmentIndex has a time axis: it is computed with compute_over_time"
        raise ValueError(msg)

    @override
    def compute_over_time(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        length = context.length
        if length is None:
            msg = "`length` is required: a value has a time axis"
            raise ValueError(msg)
        steps = torch.arange(length, device=context.device)
        index = torch.zeros(context.num_examples, length, dtype=torch.long, device=context.device)
        previous = torch.zeros(context.num_examples, dtype=torch.long, device=context.device)
        for i in range(len(self._changepoints)):
            point = values[str(i)].long()
            if ((point < previous) | (point > length)).any():
                msg = f"The change points have to increase and to be in [0, {length}]"
                raise ValueError(msg)
            index += steps >= point.unsqueeze(1)
            previous = point
        return index


class Segments(Mixture):
    r"""Implement the time series made of segments of several
    expressions, separated by change points.

    Each expression is computed for all the steps, and a segment takes
    the steps of its expression. To get the segment of each step, put a
    ``SegmentIndex`` in a model and use it as the ``index`` of a
    ``Mixture``.

    Args:
        components: The expressions, of the same kind and event shape.
        changepoints: The first step of each segment after the first one,
            see ``SegmentIndex``.

    Raises:
        TypeError: see ``Mixture`` and ``SegmentIndex``.
        ValueError: if the number of change points is not the number of
            components minus 1, see also ``Mixture`` and
            ``SegmentIndex``.

    Example usage:

    ```pycon

    >>> from startorch.temporal import Segments
    >>> Segments([0.0, 1.0], changepoints=[2]).sample(1, length=4)
    tensor([[0., 0., 1., 1.]])

    ```
    """

    def __init__(self, components: Sequence[Parameter], changepoints: Sequence[object]) -> None:
        validate_isinstance(changepoints, (list, tuple), name="changepoints")
        validate_isinstance(components, (list, tuple), name="components")
        if len(changepoints) != len(components) - 1:
            msg = (
                "The number of change points has to be the number of components minus 1 "
                f"(received {len(changepoints)} change points and {len(components)} components)"
            )
            raise ValueError(msg)
        super().__init__(components, index=SegmentIndex(changepoints))
        self._changepoints = tuple(as_expr(value) for value in changepoints)

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {
            "components": unwrap(list(self._components)),
            "changepoints": unwrap(list(self._changepoints)),
        }
