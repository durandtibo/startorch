r"""Contain the chaotic processes."""

from __future__ import annotations

from typing import Any

__all__ = ["LogisticMap"]

from coola.validation import validate_finite, validate_range
from typing_extensions import override

from startorch.core.expr import unwrap
from startorch.laws import Uniform
from startorch.ops import Clamp
from startorch.processes.process import Process
from startorch.processes.scan import prev
from startorch.utils.validation import validate_size


class LogisticMap(Process):
    r"""Implement the logistic map ``x[t] = r * x[t-1] * (1 - x[t-1])``,
    from a uniform value in ``[0, 1)``.

    Args:
        r: The parameter of the map, in ``[0, 4]``.
        shape: The event shape of the values of a step.
        warmup: The number of steps discarded before the first one.

    Raises:
        TypeError: if ``r`` is not a number.
        ValueError: if ``r`` is not in ``[0, 4]``.

    Example usage:

    ```pycon

    >>> from startorch.processes import LogisticMap
    >>> LogisticMap().sample(4, sizes={"time": 10}, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    def __init__(self, *, r: float = 4.0, shape: tuple[int, ...] = (), warmup: int = 100) -> None:
        validate_finite(r, name="r")
        validate_range(r, 0.0, 4.0, name="r")
        shape = validate_size(shape, name="shape")
        # rounding can give a value slightly above 1
        step = Clamp(min_value=0.0, max_value=1.0)(float(r) * prev("x") * (1.0 - prev("x")))
        self._args = {"r": r, "shape": shape, "warmup": warmup}
        super().__init__(
            init={"x": Uniform(shape=shape)},
            step={"x": step},
            output="x",
            warmup=warmup,
        )

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return unwrap(self._args)
