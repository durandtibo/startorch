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
from startorch.utils.tensor import insert_dims, solve_linear_recurrence
from startorch.utils.validation import validate_size, validate_stationary

if TYPE_CHECKING:
    from collections import deque
    from collections.abc import Mapping, Sequence

    from startorch.processes.scan import _Graph


class AutoRegressive(Process):
    r"""Implement an autoregressive process:
    ``x[t] = c[0] * x[t-1] + ... + c[p-1] * x[t-p] + noise[t]``.

    The coefficients can be drawn for each example. The process is not
    checked to be stationary: use ``max_abs_value`` to bound it.

    A stationary process with constant coefficients and no bound is
    computed with an FFT, see ``solve_linear_recurrence``, so the
    rounding of a value depends on the length. A coefficient that
    requires a gradient keeps the loop.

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
    def _solve(
        self,
        graph: _Graph,
        num_steps: int,
        history: Mapping[str, deque[torch.Tensor]],
        fixed: Mapping[int, torch.Tensor],
        temporal: Mapping[int, torch.Tensor],
    ) -> dict[int, torch.Tensor] | None:
        coefficient = self._args["coefficient"]
        if self._args["max_abs_value"] is not None or not isinstance(coefficient, Constant):
            return None
        # the gradient of the coefficients goes through the loop
        if coefficient.tensor.requires_grad:
            return None
        coefficients = coefficient.tensor.tolist()
        output = graph.outputs["value"]
        # the step is ``coefficient @ lags + noise``
        noise = temporal.get(graph.plan.nodes[output].inputs["1"])
        if noise is None or not _is_stable(coefficients):
            return None
        init = history["value"][0]
        forcing = _expand_steps(noise, num_steps, init)
        # the part of the first steps that comes from the values before them
        before = [sum(coefficients[t:]) for t in range(min(num_steps, len(coefficients)))]
        weights = torch.tensor(before, dtype=forcing.dtype, device=forcing.device)
        weights = weights.reshape(1, len(before), *[1] * (init.ndim - 1))
        start = forcing[:, : len(before)] + weights * init.unsqueeze(1)
        forcing = torch.cat([start, forcing[:, len(before) :]], dim=1)
        return {output: solve_linear_recurrence(forcing, coefficients)}

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return unwrap(self._args)


def _is_stable(coefficients: Sequence[float]) -> bool:
    r"""Check if a linear recurrence can be solved with an FFT.

    Args:
        coefficients: The coefficients, the one of the previous value
            first.

    Returns:
        ``True`` if the spectral radius is lower than 1, see
            ``validate_stationary``.
    """
    order = len(coefficients)
    companion = torch.zeros(order, order, dtype=torch.float64, device="cpu")
    companion[0] = torch.tensor(coefficients, dtype=torch.float64, device="cpu")
    companion[1:, :-1] = torch.eye(order - 1, dtype=torch.float64, device="cpu")
    return bool((torch.linalg.eigvals(companion).abs() <= 1.0 - 1e-6).all())


def _expand_steps(noise: torch.Tensor, num_steps: int, init: torch.Tensor) -> torch.Tensor:
    r"""Broadcast the noise of the steps to the shape of the values.

    Args:
        noise: The noise, of shape ``(num_examples, num_steps, *event)``.
        num_steps: The number of steps.
        init: A value of one step, of shape
            ``(num_examples, *value_shape)``.

    Returns:
        A view of shape ``(num_examples, num_steps, *value_shape)`` with
            the data type of ``init``.
    """
    aligned = insert_dims(noise, init.ndim + 1, dim=2)
    return aligned.expand(len(init), num_steps, *init.shape[1:]).to(init.dtype)


class Arma(Process):
    r"""Implement an ARMA process:
    ``x[t] = sum(ar[i] * x[t-1-i]) + e[t] + sum(ma[j] * e[t-1-j])``.

    It is computed with an FFT, see ``solve_linear_recurrence``, so the
    rounding of a value depends on the length.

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
        self._ar, self._ma = ar, ma
        self._args = args
        super().__init__(
            init=init,
            step={"noise": noise, "value": value},
            output="value",
            warmup=warmup,
        )

    @override
    def _solve(
        self,
        graph: _Graph,
        num_steps: int,
        history: Mapping[str, deque[torch.Tensor]],
        fixed: Mapping[int, torch.Tensor],
        temporal: Mapping[int, torch.Tensor],
    ) -> dict[int, torch.Tensor] | None:
        noise = temporal.get(graph.outputs["noise"]) if "noise" in graph.outputs else None
        # the process is stationary, which the constructor checks
        if noise is None:
            return None
        init = history["value"][0] if "value" in history else noise[:, 0]
        forcing = _expand_steps(noise, num_steps, init)
        # the moving average of the noise, which is 0 before the first step
        total = forcing
        for lag, coefficient in enumerate(self._ma, start=1):
            shifted = torch.cat([torch.zeros_like(forcing[:, :lag]), forcing[:, :-lag]], dim=1)[
                :, :num_steps
            ]
            total = total + coefficient * shifted
        return {graph.outputs["value"]: solve_linear_recurrence(total, self._ar)}

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return unwrap(self._args)
