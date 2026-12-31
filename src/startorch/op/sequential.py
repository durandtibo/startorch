r"""Contain the sequential operation."""

from __future__ import annotations

__all__ = ["Sequential"]

from typing import TYPE_CHECKING, Any

from coola.validation import validate_not_empty
from typing_extensions import override

from startorch.core.op import Op
from startorch.core.stream import Stream

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from startorch.core.field import Field
    from startorch.core.var import Var


class Sequential(Op):
    r"""Implement an operation that applies operations in order.

    The first operation receives the inputs, and each other one the
    output of the previous one, so it has to accept one input.

    Args:
        ops: The operations or their configurations.

    Raises:
        TypeError: if an element of ``ops`` is not an operation.
        ValueError: if there is no operation, or one after the first
            does not accept one input.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Abs, Sequential, Sqrt
    >>> op = Sequential([Abs(), Sqrt()])
    >>> op.apply(torch.tensor([-4.0, 9.0]))
    tensor([2., 3.])

    ```
    """

    def __init__(self, ops: Sequence[Op | dict]) -> None:
        super().__init__()
        validate_not_empty(ops, name="ops")
        self._ops = [Op.resolve(item) for item in ops]
        for op in self._ops:
            if op.num_outputs != 1:
                msg = f"The operations have to have one output (received {type(op).__qualname__})"
                raise ValueError(msg)
        for op in self._ops[1:]:
            op.check_num_inputs(1)

    @override
    def check_num_inputs(self, num_inputs: int) -> None:
        self._ops[0].check_num_inputs(num_inputs)

    @override
    def infer_var(self, *variables: Var) -> Any:
        output = self._ops[0].infer_var(*variables)
        for op in self._ops[1:]:
            output = op.infer_var(output)
        return output

    @override
    def compute_batch(
        self, values: Sequence[torch.Tensor], *, rng: torch.Generator | Stream | int | None = None
    ) -> Any:
        stream = Stream.from_rng(rng)
        output = self._ops[0].compute_batch(values, rng=stream.child("0"))
        for i, op in enumerate(self._ops[1:], start=1):
            output = op.compute_batch([output], rng=stream.child(str(i)))
        return output

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        output = self._ops[0].apply(*inputs, rng=stream.child("0"))
        for i, op in enumerate(self._ops[1:], start=1):
            output = op.apply(output, rng=stream.child(str(i)))
        return output

    @override
    def _infer(self, *fields: Field) -> Field:
        output = self._ops[0].infer(*fields)
        for op in self._ops[1:]:
            output = op.infer(output)
        return output
