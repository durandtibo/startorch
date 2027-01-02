r"""Contain the time series with changes of level."""

from __future__ import annotations

__all__ = ["ChangeFlags", "ChangePoints", "SegmentValues"]

from typing import TYPE_CHECKING, ClassVar

from coola.validation import validate_finite, validate_ge, validate_number, validate_range
from typing_extensions import override

from startorch import constants as ct
from startorch.core.op import Op
from startorch.core.var import Var
from startorch.datasets.base import DatasetModel
from startorch.laws import Bernoulli, Normal
from startorch.utils.validation import validate_noise_std

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import torch


class ChangeFlags(Op):
    r"""Implement the operation that removes the change of the first time
    step.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.timeseries.change_points import ChangeFlags
    >>> ChangeFlags().apply(torch.tensor([[1, 0, 1]]))
    tensor([[0, 0, 1]])

    ```
    """

    @property
    @override
    def axis(self) -> str | None:
        return "time"

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        flags = inputs[0].clone()
        flags[:, :1] = 0
        return flags

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("int", (), categories=2)


class SegmentValues(Op):
    r"""Implement the operation that gives the value of the segment of
    each time step.

    The inputs are the flags of the starts of the segments and a value
    for each possible segment, both of shape ``(num_examples, length)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.timeseries.change_points import SegmentValues
    >>> SegmentValues().apply(torch.tensor([[0, 0, 1]]), torch.tensor([[1.0, 2.0, 3.0]]))
    tensor([[1., 1., 2.]])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    @property
    @override
    def axis(self) -> str | None:
        return "time"

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        flags, values = inputs
        return values.gather(1, flags.cumsum(dim=1))

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("float")


class ChangePoints(DatasetModel):
    r"""Implement time series with changes of level.

    A series is made of segments of constant level plus a Gaussian
    noise. Each step after the first one starts a new segment with the
    probability ``rate``, and the level of a segment is a Normal value of
    standard deviation ``level_std``. The batch has the keys ``value``
    and ``target``, 1 at the first step of each new segment and 0
    otherwise.

    Args:
        rate: The probability of a change at each step, in ``[0, 1]``.
        level_std: The standard deviation of the levels, finite and
            non-negative.
        noise_std: The standard deviation of the noise, finite and
            non-negative.

    Raises:
        TypeError: if a parameter is not a number.
        ValueError: if a parameter is not in its range.

    Example usage:

    ```pycon

    >>> from startorch.datasets.timeseries import ChangePoints
    >>> ChangePoints().sample(2, sizes={"time": 5}, rng=1)
    {'value': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {ct.VALUE: "input", ct.TARGET: "target"}

    def __init__(
        self, *, rate: float = 0.05, level_std: float = 2.0, noise_std: float = 0.5
    ) -> None:
        validate_number(rate, name="rate")
        validate_range(rate, 0.0, 1.0, name="rate")
        validate_finite(level_std, name="level_std")
        validate_ge(level_std, 0, name="level_std")
        super().__init__(
            rate=float(rate),
            level_std=float(level_std),
            noise_std=validate_noise_std(noise_std),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        variables = {
            "change": Bernoulli(self._args["rate"], axes="time"),
            ct.TARGET: ChangeFlags()("change"),
            "levels": self._args["level_std"] * Normal(axes="time"),
            ct.VALUE: SegmentValues()(ct.TARGET, "levels")
            + self._args["noise_std"] * Normal(axes="time"),
        }
        return variables, [ct.VALUE, ct.TARGET]
