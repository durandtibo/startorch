r"""Contain the marked multivariate Hawkes process."""

from __future__ import annotations

__all__ = ["HawkesGaps", "MarkedHawkes"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_finite, validate_gt
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Ref
from startorch.core.op import Op
from startorch.core.var import Var
from startorch.datasets.base import DatasetModel
from startorch.datasets.events.utils import FirstIndex, FirstTime
from startorch.laws import Uniform
from startorch.ops import Cast, Exp, Lookup, Select, Stack
from startorch.processes import Scan, prev
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import validate_all_finite, validate_ndim, validate_stationary

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class HawkesGaps(Op):
    r"""Implement the time to the next event of each type of a Hawkes
    process with an exponential kernel, if no other event happens before.

    The inputs are the excitation of each type, of shape
    ``(..., num_types)``, and uniform values of shape
    ``(..., 2, num_types)``.

    Args:
        baseline: The rate of each type without events.
        decay: The speed at which the rates return to the baseline.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.events.hawkes import HawkesGaps
    >>> op = HawkesGaps(baseline=torch.tensor([1.0]), decay=1.0)
    >>> op.apply(torch.zeros(1), torch.full((2, 1), 0.5))
    tensor([0.6931])

    ```
    """

    num_inputs = 2

    def __init__(self, *, baseline: torch.Tensor, decay: float) -> None:
        super().__init__()
        self._baseline = baseline
        self._decay = decay

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        excitation, uniform = inputs
        regular, excited = (-torch.log1p(-uniform)).unbind(dim=-2)
        # the next event of the baseline alone
        regular = regular / self._baseline.to(excitation)
        # the next event of the excitation alone, which does not exist if the value is infinite
        remaining = 1.0 - self._decay * excited / excitation.clamp(min=1e-30)
        return torch.minimum(regular, -remaining.clamp(min=0.0).log() / self._decay)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("float", variables[0].shape)


class MarkedHawkes(DatasetModel):
    r"""Implement a marked multivariate Hawkes process with an exponential
    kernel: events of several types, where each event raises the rates of
    the next ones.

    The rate of the type ``i`` at time ``t`` is ``baseline[i]`` plus the
    sum over the earlier events ``(s, j)`` of
    ``branching[i, j] * decay * exp(-decay * (t - s))``. The sampling is
    exact. The keys ``'time'`` and ``'mark'``, the time and the type of
    each event, have the shape ``(num_examples, length)``.

    Args:
        baseline: The rate of each type without events, of shape
            ``(num_types,)``, greater than 0.
        branching: The matrix of shape ``(num_types, num_types)``:
            ``branching[i, j]`` is the mean number of events of type
            ``i`` caused by an event of type ``j``, non-negative, with a
            spectral radius lower than 1.
        decay: The speed at which the rates return to the baseline,
            greater than 0.

    Raises:
        TypeError: if ``decay`` is not a number.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.events import MarkedHawkes
    >>> dataset = MarkedHawkes([1.0, 0.5], [[0.2, 0.4], [0.0, 0.3]])
    >>> sorted(dataset.sample(2, sizes={"time": 5}, rng=1))
    ['mark', 'time']

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {ct.TIME: "target", "mark": "target"}

    def __init__(
        self,
        baseline: torch.Tensor | Sequence[float],
        branching: torch.Tensor | Sequence[Sequence[float]],
        *,
        decay: float = 1.0,
    ) -> None:
        rates = to_data_tensor(baseline).to(dtype=torch.float32, device="cpu", copy=True)
        validate_ndim(rates, 1, "baseline")
        validate_all_finite(rates, "baseline")
        if rates.numel() == 0 or torch.any(rates <= 0):
            msg = "`baseline` has to have at least one value, all greater than 0"
            raise ValueError(msg)
        matrix = to_data_tensor(branching).to(dtype=torch.float32, device="cpu", copy=True)
        if matrix.shape != (rates.numel(), rates.numel()):
            msg = (
                f"`branching` has to have the shape ({rates.numel()}, {rates.numel()}) "
                f"(received {tuple(matrix.shape)})"
            )
            raise ValueError(msg)
        validate_all_finite(matrix, "branching")
        if torch.any(matrix < 0):
            msg = "All the `branching` values have to be non-negative"
            raise ValueError(msg)
        validate_stationary(matrix, "branching")
        validate_finite(decay, name="decay")
        validate_gt(decay, 0, name="decay")
        super().__init__(baseline=rates, branching=matrix, decay=float(decay))

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        dtype = torch.get_default_dtype()
        baseline = self._args["baseline"].to(dtype)
        branching, decay = self._args["branching"].to(dtype), self._args["decay"]
        num_types = baseline.numel()
        gap, mark = FirstTime()("gaps"), FirstIndex()("gaps")
        step = {
            "uniform": Uniform(shape=(2, num_types)),
            "gaps": HawkesGaps(baseline=baseline, decay=decay)(prev("excitation"), "uniform"),
            "gap": gap,
            "mark": mark,
            "time": prev("time") + Ref("gap"),
            "excitation": prev("excitation") * Exp()(-decay * Ref("gap"))
            + decay * Lookup(branching.T)(Stack()("mark")),
            "record": Stack()("time", Ref("mark") * 1.0),
        }
        variables = {
            "record": Scan(
                init={"time": 0.0, "excitation": torch.zeros(num_types, device="cpu")},
                step=step,
                output="record",
            ),
            ct.TIME: Select(0)("record"),
            "mark": Cast("long", num_categories=num_types)(Select(1)("record")),
        }
        return variables, [ct.TIME, "mark"]
