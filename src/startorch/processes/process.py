r"""Contain the base classes of the processes."""

from __future__ import annotations

__all__ = ["Process", "Signal"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from typing_extensions import override

from startorch.core.expr import Expr
from startorch.core.var import Var
from startorch.processes.scan import Scan
from startorch.utils.validation import validate_size

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

    from startorch.core.expr import Context
    from startorch.core.keys import Keys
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

    >>> from startorch.processes import Garch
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
    r"""Define the base class of the time series that are computed for
    all the steps at once.

    A child class implements ``generate``, and sets ``kind``. A child
    class whose ``generate`` draws no random number overrides ``draws``.

    Args:
        shape: The event shape of the values of a step.

    Raises:
        TypeError: if ``shape`` is not a tuple of integers.
        ValueError: if a dimension is negative.

    Example usage:

    ```pycon

    >>> from startorch.processes import Arange
    >>> Arange().sample(2, sizes={"time": 3})
    tensor([[0, 1, 2],
            [0, 1, 2]])

    ```
    """

    kind: ClassVar[Kind] = "float"

    def __init__(self, *, shape: tuple[int, ...] = ()) -> None:
        super().__init__()
        self._shape = validate_size(shape, name="shape")

    @abstractmethod
    def generate(self, size: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        r"""Generate the time series.

        Args:
            size: The shape ``(num_examples, length, *shape)``.
            keys: The noise of the stream of the process.

        Returns:
            The values.
        """

    @property
    @override
    def draws(self) -> bool:
        return True

    @property
    @override
    def axis(self) -> str | None:
        return "time"

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        return Var(self.kind, self._shape, axes=("time",))

    @override
    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        if context.length is None:
            msg = "The size of the 'time' axis is required, see `sizes`"
            raise ValueError(msg)
        size = (context.num_examples, context.length, *self._shape)
        return self.generate(size, keys=context.keys(stream))
