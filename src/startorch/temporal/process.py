r"""Contain the base classes of the processes."""

from __future__ import annotations

__all__ = ["Process", "Signal"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from typing_extensions import override

from startorch.core.expr import Expr
from startorch.core.var import Var
from startorch.temporal.scan import Scan
from startorch.utils.validation import validate_size

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

    from startorch.core.expr import Context
    from startorch.core.stream import Stream
    from startorch.core.var import Kind


class Process(Scan, ABC):
    r"""Define the base class of the processes that are a recurrence.

    A child class builds the step, and implements ``_get_repr_args`` to
    return its own arguments, used by its representation and its
    configuration.

    Args:
        init: See ``Scan``.
        step: See ``Scan``.
        output: See ``Scan``.
        warmup: See ``Scan``.

    Raises:
        TypeError: see ``Scan``.
        ValueError: see ``Scan``.

    Example usage:

    ```pycon

    >>> from startorch.temporal import Garch
    >>> Garch(warmup=10)
    Garch(omega=0.1, alpha=0.1, beta=0.8, shape=(), warmup=10)

    ```
    """

    @override
    @abstractmethod
    def _get_repr_args(self) -> dict[str, Any]:
        r"""Get the arguments of the constructor of the child class.

        Returns:
            The arguments.
        """


class Signal(Expr, ABC):
    r"""Define the base class of the time series that are computed for all
    the steps at once.

    A child class implements ``generate``, and sets ``kind``.

    Args:
        shape: The event shape of the values of a step.

    Raises:
        TypeError: if ``shape`` is not a tuple of integers.
        ValueError: if a dimension is negative.

    Example usage:

    ```pycon

    >>> from startorch.temporal import Arange
    >>> Arange().sample(2, length=3)
    tensor([[0, 1, 2],
            [0, 1, 2]])

    ```
    """

    kind: ClassVar[Kind] = "float"

    def __init__(self, *, shape: tuple[int, ...] = ()) -> None:
        super().__init__()
        self._shape = validate_size(shape, name="shape")

    @abstractmethod
    def generate(
        self, size: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        r"""Generate the time series.

        Args:
            size: The shape ``(num_examples, length, *shape)``.
            generator: The random number generator.
            device: The device of the values.

        Returns:
            The values.
        """

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        return Var(self.kind, self._shape, time=True)

    @override
    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        msg = f"{type(self).__qualname__} has a time axis: it is computed with compute_over_time"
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
        size = (context.num_examples, context.length, *self._shape)
        return self.generate(size, generator=context.generator(stream), device=context.device)
