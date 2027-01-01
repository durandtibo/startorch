r"""Contain the sequential operation."""

from __future__ import annotations

__all__ = ["Sequential"]

from typing import TYPE_CHECKING

from coola.validation import validate_not_empty
from typing_extensions import override

from startorch.core.op import Op

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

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
    >>> from startorch.ops import Abs, Sequential, Sqrt
    >>> op = Sequential([Abs(), Sqrt()])
    >>> op.apply(torch.tensor([-4.0, 9.0]))
    tensor([2., 3.])

    ```
    """

    def __init__(self, ops: Sequence[Op | dict]) -> None:
        super().__init__()
        validate_not_empty(ops, name="ops")
        self._ops = [Op.resolve(item) for item in ops]
        for op in self._ops[1:]:
            op.check_num_inputs(1)

    @override
    def check_num_inputs(self, num_inputs: int) -> None:
        self._ops[0].check_num_inputs(num_inputs)

    @property
    @override
    def axis(self) -> str | tuple[str, ...] | None:
        return next((op.axis for op in self._ops if op.axis is not None), None)

    @override
    def compute_batch(self, values: Sequence[torch.Tensor]) -> torch.Tensor:
        output = self._compute_one(self._ops[0], values)
        for op in self._ops[1:]:
            output = self._compute_one(op, [output])
        return output

    def _compute_one(self, op: Op, inputs: Sequence[torch.Tensor]) -> torch.Tensor:
        r"""Compute the values of one of the operations of an expression.

        Args:
            op: The operation.
            inputs: The values of its inputs.

        Returns:
            The output.
        """
        if self.axis is not None and op.axis is None:
            # an operation that does not combine the steps receives them as examples
            size = inputs[0].shape[:2]
            flat = [value.flatten(0, 1) for value in inputs]
            return op.compute_batch(flat).unflatten(0, size)
        return op.compute_batch(inputs)

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        output = self._ops[0].apply(*inputs)
        for op in self._ops[1:]:
            output = op.apply(output)
        return output

    @override
    def infer(self, *variables: Var) -> Var:
        output = self._ops[0].infer_var(*variables)
        for op in self._ops[1:]:
            output = op.infer_var(output)
        return output
