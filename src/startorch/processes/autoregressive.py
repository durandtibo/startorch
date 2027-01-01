r"""Contain the autoregressive processes."""

from __future__ import annotations

__all__ = ["Arma", "AutoRegressive"]

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import torch
from coola.validation import (
    validate_finite,
    validate_ge,
    validate_gt,
    validate_int,
    validate_isinstance,
)
from typing_extensions import override

from startorch.core.expr import Constant, Expr, Ref, as_expr, unwrap
from startorch.laws import Normal
from startorch.ops import Clamp
from startorch.processes.process import Process
from startorch.processes.scan import lags, prev
from startorch.utils.validation import validate_size, validate_stationary

if TYPE_CHECKING:
    from collections.abc import Sequence


class AutoRegressive(Process):
    r"""Implement an autoregressive process:
    ``x[t] = c[0] * x[t-1] + ... + c[p-1] * x[t-p] + noise[t]``.

    The coefficients can be drawn for each example. The process is not
    checked to be stationary: use ``max_abs_value`` to bound it.

    Args:
        coefficient: The coefficients ``c``, the one of the previous step
            first: numbers, or an expression of event shape ``(order,)``.
        order: The number of coefficients, required if ``coefficient`` is
            an expression.
        noise: The expression of the noise of a step. ``None`` means a
            standard Normal law of event shape ``shape``.
        value: The value before the first step, the same for all
            the lags.
        max_abs_value: The bound of the absolute value of the values, or
            ``None``.
        shape: The event shape of the values of a step.
        warmup: The number of steps discarded before the first one.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if ``order`` is missing or lower than 1, or
            ``max_abs_value`` is not greater than 0.

    Example usage:

    ```pycon

    >>> from startorch.processes import AutoRegressive
    >>> AutoRegressive([0.5, 0.2]).sample(4, sizes={"time": 10}, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    def __init__(
        self,
        coefficient: Sequence[float] | torch.Tensor | Expr | str | dict,
        *,
        order: int | None = None,
        noise: Expr | str | float | dict | None = None,
        value: Expr | str | float | dict = 0.0,
        max_abs_value: float | None = None,
        shape: tuple[int, ...] = (),
        warmup: int = 100,
    ) -> None:
        shape = validate_size(shape, name="shape")
        coefficient = as_expr(coefficient)
        if order is None:
            if not isinstance(coefficient, Constant) or coefficient.tensor.ndim != 1:
                msg = "`order` is required if `coefficient` is not a list of numbers"
                raise ValueError(msg)
            order = len(coefficient.tensor)
        validate_int(order, name="order")
        validate_ge(order, 1, name="order")
        noise = Normal(shape=shape) if noise is None else as_expr(noise)
        output = Ref("coefficient") @ lags("value", order) + noise
        if max_abs_value is not None:
            validate_finite(max_abs_value, name="max_abs_value")
            validate_gt(max_abs_value, 0, name="max_abs_value")
            output = Clamp(min_value=-max_abs_value, max_value=max_abs_value)(output)
        args = {
            "coefficient": coefficient,
            "order": order,
            "noise": noise,
            "value": as_expr(value),
            "max_abs_value": max_abs_value,
            "shape": shape,
            "warmup": warmup,
        }
        self._args = args
        super().__init__(
            init={"coefficient": coefficient, "value": args["value"]},
            step={"coefficient": prev("coefficient"), "value": output},
            output="value",
            warmup=warmup,
        )

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return unwrap(self._args)


class Arma(Process):
    r"""Implement an ARMA process:
    ``x[t] = sum(ar[i] * x[t-1-i]) + e[t] + sum(ma[j] * e[t-1-j])``.

    Args:
        ar: The autoregressive coefficients, of a stationary process.
        ma: The moving average coefficients.
        noise: The expression of the noise ``e`` of a step. ``None``
            means a standard Normal law of event shape ``shape``.
        shape: The event shape of the values of a step.
        warmup: The number of steps discarded before the first one.

    Raises:
        TypeError: if ``ar`` or ``ma`` is not iterable or a coefficient
            is not a number.
        ValueError: if a coefficient is not finite or the process is not
            stationary.

    Example usage:

    ```pycon

    >>> from startorch.processes import Arma
    >>> Arma(ar=[0.5], ma=[0.3]).sample(4, sizes={"time": 10}, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    def __init__(
        self,
        *,
        ar: Sequence[float] = (),
        ma: Sequence[float] = (),
        noise: Expr | str | float | dict | None = None,
        shape: tuple[int, ...] = (),
        warmup: int = 100,
    ) -> None:
        shape = validate_size(shape, name="shape")
        for name, coefficients in (("ar", ar), ("ma", ma)):
            validate_isinstance(coefficients, Iterable, name=name)
            for coefficient in coefficients:
                validate_finite(coefficient, name=name)
        ar, ma = [float(c) for c in ar], [float(c) for c in ma]
        if ar:
            companion = torch.zeros(len(ar), len(ar), dtype=torch.float64, device="cpu")
            companion[0] = torch.tensor(ar, dtype=torch.float64, device="cpu")
            companion[1:, :-1] = torch.eye(len(ar) - 1, dtype=torch.float64, device="cpu")
            validate_stationary(companion, "ar")
        noise = Normal(shape=shape) if noise is None else as_expr(noise)
        init = {}
        value = Ref("noise")
        if ar:
            value = value + Constant(torch.tensor(ar, device="cpu")) @ lags("value", len(ar))
            init["value"] = 0.0
        if ma:
            value = value + Constant(torch.tensor(ma, device="cpu")) @ lags("noise", len(ma))
            init["noise"] = 0.0
        args = {"ar": ar, "ma": ma, "noise": noise, "shape": shape, "warmup": warmup}
        self._args = args
        super().__init__(
            init=init,
            step={"noise": noise, "value": value},
            output="value",
            warmup=warmup,
        )

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return unwrap(self._args)
