r"""Contain the regime switching series."""

from __future__ import annotations

__all__ = ["RegimeSwitching"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch import constants as ct
from startorch.datasets.base import DatasetModel
from startorch.laws import Normal
from startorch.ops import Lut
from startorch.processes import Markov, Scan, prev
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import validate_all_finite, validate_ndim

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class RegimeSwitching(DatasetModel):
    r"""Implement a series that switches between regimes, with the true
    regime of each step.

    The regime ``state`` is a Markov chain, and the value is an
    auto-regression of order 1 whose parameters depend on the regime:
    ``value[t] = means[s] + coefficients[s] * value[t-1] + stds[s] * e[t]``
    with ``s = state[t]`` and standard Normal values ``e``. The value
    before the first step is 0, and the first state has the same
    probability for all the regimes.

    Args:
        transition: The weights of the transitions, of shape
            ``(num_regimes, num_regimes)``, see ``processes.Markov``.
        means: The constant of each regime, of shape ``(num_regimes,)``.
        stds: The standard deviation of the noise of each regime,
            non-negative.
        coefficients: The coefficient of the previous value of each
            regime. ``None`` means 0 for all the regimes, so the values
            of a regime are independent.

    Raises:
        ValueError: if an argument has not the expected shape or a value
            is not valid, or at sampling if the values diverge.

    Example usage:

    ```pycon

    >>> from startorch.datasets.timeseries import RegimeSwitching
    >>> dataset = RegimeSwitching([[9, 1], [1, 9]], means=[-1.0, 1.0], stds=[0.1, 0.5])
    >>> sorted(dataset.sample(2, sizes={"time": 5}, rng=1))
    ['state', 'value']

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {ct.VALUE: "input", ct.STATE: "target"}

    def __init__(
        self,
        transition: torch.Tensor | Sequence[Sequence[float]],
        *,
        means: torch.Tensor | Sequence[float],
        stds: torch.Tensor | Sequence[float],
        coefficients: torch.Tensor | Sequence[float] | None = None,
    ) -> None:
        matrix = to_data_tensor(transition).to(dtype=torch.float32, device="cpu", copy=True)
        validate_ndim(matrix, 2, "transition")
        num_regimes = matrix.shape[0]
        coefficients = [0.0] * num_regimes if coefficients is None else coefficients
        vectors = {}
        for name, value in (("means", means), ("stds", stds), ("coefficients", coefficients)):
            vector = to_data_tensor(value).to(dtype=torch.float32, device="cpu", copy=True)
            if vector.shape != (num_regimes,):
                msg = (
                    f"`{name}` has to have the shape ({num_regimes},) "
                    f"(received {tuple(vector.shape)})"
                )
                raise ValueError(msg)
            validate_all_finite(vector, name)
            vectors[name] = vector
        if torch.any(vectors["stds"] < 0):
            msg = "All the `stds` values have to be non-negative"
            raise ValueError(msg)
        super().__init__(transition=matrix, **vectors)

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        dtype = torch.get_default_dtype()
        means, stds, coefficients = (
            self._args[name].to(dtype) for name in ("means", "stds", "coefficients")
        )
        value = (
            Lut(means)(ct.STATE)
            + Lut(coefficients)(ct.STATE) * prev("x")
            + Lut(stds)(ct.STATE) * Normal()
        )
        variables = {
            ct.STATE: Markov(self._args["transition"]),
            ct.VALUE: Scan(init={"x": 0.0}, step={"x": value}, output="x"),
        }
        return variables, [ct.VALUE, ct.STATE]
