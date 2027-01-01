r"""Contain the operations along the time axis, the second dimension of
``(batch, seq, *feature)``."""

from __future__ import annotations

__all__ = [
    "Cumsum",
    "FractionalIntegration",
    "ObservedMask",
    "ObservedSteps",
    "ObservedValues",
    "Sort",
]

from abc import ABC
from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_isinstance, validate_number, validate_range
from typing_extensions import override

from startorch.core.op import Op
from startorch.core.var import Var
from startorch.ops.utils import check_kind, check_value_and_mask
from startorch.utils.mask import find_real_steps

if TYPE_CHECKING:
    from collections.abc import Sequence


class Cumsum(Op):
    r"""Implement the operation that computes the cumulative sum over an
    axis.

    The input has the shape ``(batch, seq, *feature)``.

    Args:
        axis: The name of the axis, in a graph of variables.

    Raises:
        TypeError: if ``axis`` is not a string.
        ValueError: at application, if the input has less than 2
            dimensions.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Cumsum
    >>> Cumsum().apply(torch.ones(2, 4))
    tensor([[1., 2., 3., 4.],
            [1., 2., 3., 4.]])

    ```
    """

    def __init__(self, *, axis: str = "time") -> None:
        super().__init__()
        validate_isinstance(axis, str, name="axis")
        self._axis = axis

    @property
    @override
    def axis(self) -> str | None:
        return self._axis

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (value,) = inputs
        _validate_time_axis(value)
        return value.cumsum(dim=1)

    @override
    def invert(
        self, output: torch.Tensor, inputs: Sequence[torch.Tensor | None]
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        # the increments: the Jacobian is triangular with a unit diagonal
        source = output.clone()
        source[:, 1:] -= output[:, :-1]
        return source, output.new_zeros(())

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        # the sum of booleans counts them
        return Var("int" if var.kind == "bool" else var.kind, var.shape)


class FractionalIntegration(Op):
    r"""Implement the fractional integration of series, the filter
    ``(1 - B) ** -d`` where ``B`` is the lag operator.

    The value at step ``t`` is ``sum(w[k] * x[t - k] for k <= t)``, with
    ``w[0] = 1`` and ``w[k] = w[k - 1] * (k - 1 + d) / k``. The input
    before the first step is 0. White noise gives fractional noise, which
    has long memory for ``0 < d < 0.5``, and an ARMA process gives an
    ARFIMA process:
    ``FractionalIntegration(0.3)(processes.Arma(ar=[0.5]))``.

    A ``d`` of 0 keeps the series, 1 gives its cumulative sum.

    Args:
        d: The order of integration, in ``[-1, 1]``.
        axis: The axis of the steps.

    Raises:
        TypeError: if ``d`` is not a number or ``axis`` is not a string,
            or when a model is built, if the values are boolean.
        ValueError: if ``d`` is not in ``[-1, 1]``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import FractionalIntegration
    >>> FractionalIntegration(0.5).apply(torch.tensor([[1.0, 0.0, 0.0]]))
    tensor([[1.0000, 0.5000, 0.3750]])

    ```
    """

    def __init__(self, d: float, *, axis: str = "time") -> None:
        super().__init__()
        validate_number(d, name="d")
        validate_range(d, -1.0, 1.0, name="d")
        validate_isinstance(axis, str, name="axis")
        self._d = float(d)
        self._axis = axis

    @property
    @override
    def axis(self) -> str | None:
        return self._axis

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (value,) = inputs
        _validate_time_axis(value)
        if not value.is_floating_point():
            value = value.to(torch.get_default_dtype())
        num_examples, num_steps = value.shape[:2]
        if not value.numel():
            return value.clone()
        k = torch.arange(1, num_steps, dtype=torch.float64, device="cpu")
        weights = torch.cat([k.new_ones(1), ((k - 1 + self._d) / k).cumprod(dim=0)])
        # one convolution per feature of each example, which only reads the past
        series = value.reshape(num_examples, num_steps, -1).movedim(1, 2)
        flat = series.reshape(-1, 1, num_steps)
        kernel = weights.flip(0).to(value).reshape(1, 1, -1)
        output = torch.nn.functional.conv1d(flat, kernel, padding=num_steps - 1)
        output = output[..., :num_steps].reshape(series.shape)
        return output.movedim(2, 1).reshape(value.shape)

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        check_kind(self, var, ("float", "int"))
        return Var("float", var.shape)


class _Observed(Op, ABC):
    r"""Define the base class of the operations that move the observed
    steps of series to their start.

    The inputs of a child class end with the flags of the observed steps,
    of shape ``(batch, seq)``, and optionally the padding mask of the
    same shape, whose padded steps are not observed.

    Args:
        axis: The name of the axis of the steps, in a graph of variables.

    Raises:
        TypeError: if ``axis`` is not a string.
    """

    takes_mask: ClassVar[bool] = True
    num_inputs: ClassVar[int | None] = None

    def __init__(self, *, axis: str = "time") -> None:
        super().__init__()
        validate_isinstance(axis, str, name="axis")
        self._axis = axis

    @property
    @override
    def axis(self) -> str | None:
        return self._axis

    @override
    def check_num_inputs(self, num_inputs: int) -> None:
        expected = (self.num_data_inputs, self.num_data_inputs + 1)
        if num_inputs not in expected:
            msg = (
                f"{type(self).__qualname__} takes {expected[0]} or {expected[1]} inputs "
                f"(received {num_inputs})"
            )
            raise ValueError(msg)

    def _order(self, inputs: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Find the order that moves the observed steps to the start.

        Args:
            inputs: The inputs of the operation.

        Returns:
            The step of each position, and the flags of the positions of
                observed steps, both of shape ``(batch, seq)``.
        """
        _validate_time_axis(inputs[0])
        position = self.num_data_inputs - 1
        observed = inputs[position].bool()
        if len(inputs) > self.num_data_inputs:
            # the check of the shape and of the data type of the mask
            find_real_steps(inputs[-1], inputs[0], "value")
            observed = observed & inputs[-1].to(observed.device)
        # a stable sort moves the observed steps to the start and keeps their order
        order = (~observed).long().argsort(dim=1, stable=True)
        return order, observed.gather(1, order)


class ObservedValues(_Observed):
    r"""Implement the values of the observed steps of series, moved to
    the start and followed by zeros.

    The inputs are the values, of shape ``(batch, seq, *feature)``, the
    flags of the observed steps and optionally the padding mask, both of
    shape ``(batch, seq)``.

    Raises:
        ValueError: at application, if the values have less than 2
            dimensions.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import ObservedValues
    >>> ObservedValues().apply(torch.tensor([[5, 6, 7]]), torch.tensor([[False, True, True]]))
    tensor([[6, 7, 0]])

    ```
    """

    num_data_inputs: ClassVar[int] = 2

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        order, mask = self._order(inputs)
        value = inputs[0]
        shape = (*order.shape, *[1] * (value.ndim - 2))
        values = value.gather(1, order.reshape(shape).expand_as(value))
        return values.masked_fill(~mask.reshape(shape), 0)

    @override
    def infer(self, *variables: Var) -> Var:
        var = variables[0]
        return Var(var.kind, var.shape, categories=var.categories)


class ObservedSteps(_Observed):
    r"""Implement the index of the step of each observed value, see
    ``ObservedValues``.

    The inputs are the flags of the observed steps and optionally the
    padding mask, both of shape ``(batch, seq)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import ObservedSteps
    >>> ObservedSteps().apply(torch.tensor([[False, True, True]]))
    tensor([[1, 2, 0]])

    ```
    """

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        order, mask = self._order(inputs)
        return order.masked_fill(~mask, 0)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("int", ())


class ObservedMask(_Observed):
    r"""Implement the mask of the observations, ``True`` for the first
    observations of each series, see ``ObservedValues``.

    The inputs are the flags of the observed steps and optionally the
    padding mask, both of shape ``(batch, seq)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import ObservedMask
    >>> ObservedMask().apply(torch.tensor([[False, True, True]]))
    tensor([[ True,  True, False]])

    ```
    """

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return self._order(inputs)[1]

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("bool", ())


class Sort(Op):
    r"""Implement the operation that sorts the values over time.

    The inputs are the values, of shape ``(batch, seq, *feature)``, and
    optionally the padding mask of shape ``(batch, seq)``: only the real
    steps are then sorted, and the padded steps keep their values. Each
    feature is sorted on its own.

    Args:
        descending: If ``True``, the values are sorted in descending
            order.
        axis: The name of the axis, in a graph of variables.

    Raises:
        TypeError: if ``descending`` is not a ``bool`` or ``axis`` is
            not a string.
        ValueError: at application, if the values have less than 2
            dimensions.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Sort
    >>> Sort().apply(torch.tensor([[3, 1, 2]]))
    tensor([[1, 2, 3]])

    ```
    """

    takes_mask: ClassVar[bool] = True

    num_inputs: ClassVar[int | None] = None

    def __init__(self, *, descending: bool = False, axis: str = "time") -> None:
        super().__init__()
        validate_isinstance(descending, bool, name="descending")
        self._descending = descending
        validate_isinstance(axis, str, name="axis")
        self._axis = axis

    @property
    @override
    def axis(self) -> str | None:
        return self._axis

    @override
    def check_num_inputs(self, num_inputs: int) -> None:
        check_value_and_mask(self, num_inputs)

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        value = inputs[0]
        _validate_time_axis(value)
        real = find_real_steps(inputs[1], value, "value") if len(inputs) > 1 else None
        values, order = value.sort(dim=1, descending=self._descending)
        if real is None:
            return values
        real = real.expand_as(value)
        # a stable sort moves the padded values after the real ones and keeps their order
        padded = (~real.gather(1, order)).long()
        order = order.gather(1, padded.argsort(dim=1, stable=True))
        return torch.where(real, value.gather(1, order), value)

    @override
    def infer(self, *variables: Var) -> Var:
        var = variables[0]
        return Var(var.kind, var.shape, categories=var.categories)


def _validate_time_axis(value: torch.Tensor) -> None:
    r"""Check that values have a time axis.

    Args:
        value: The values.

    Raises:
        ValueError: if the values have less than 2 dimensions.
    """
    if value.ndim < 2:
        msg = (
            f"The values have to have the shape (batch, seq, *feature) "
            f"(received {tuple(value.shape)})"
        )
        raise ValueError(msg)
