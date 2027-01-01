r"""Contain the task of modular arithmetic."""

from __future__ import annotations

__all__ = ["ModularArithmetic", "ModularTokens"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_ge, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.datasets.base import DatasetModel
from startorch.datasets.sequence.utils import TokenOp, check_length
from startorch.laws import Integer
from startorch.ops import Select
from startorch.temporal import Arange

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.stream import Stream

# the tokens that are not numbers
_BLANK = 0
_OPERATOR = 1
_EQUALS = 2
_NUM_SPECIAL = 3

_OPERATIONS = {"add": torch.add, "subtract": torch.sub, "multiply": torch.mul}


class ModularTokens(TokenOp):
    r"""Implement the operation that makes the input and the target of
    modular arithmetic.

    The inputs are the time steps, of shape ``(num_examples, length)``,
    and the two numbers repeated over time, of shape
    ``(num_examples, length, 2)``. The output has the shape
    ``(num_examples, length, 2)``: input and target.

    Args:
        modulus: The modulus.
        operation: ``'add'``, ``'subtract'`` or ``'multiply'``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.modular import ModularTokens
    >>> op = ModularTokens(modulus=5, operation="add")
    >>> op.apply(torch.arange(4).view(1, 4), torch.tensor([[[3, 4]]]).expand(1, 4, 2))[..., 0]
    tensor([[6, 1, 7, 2]])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    def __init__(self, *, modulus: int, operation: str) -> None:
        super().__init__(num_columns=2, num_tokens=modulus + _NUM_SPECIAL)
        self._modulus = modulus
        self._operation = operation

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        steps, numbers = inputs
        check_length(steps.shape[1], 4)
        first, second = numbers[:, 0].unbind(dim=-1)
        result = _OPERATIONS[self._operation](first, second).remainder(self._modulus)
        tokens = steps.new_zeros(steps.shape)
        tokens[:, 0] = first + _NUM_SPECIAL
        tokens[:, 1] = _OPERATOR
        tokens[:, 2] = second + _NUM_SPECIAL
        tokens[:, 3] = _EQUALS
        target = steps.new_full(steps.shape, _BLANK)
        target[:, 3] = result + _NUM_SPECIAL
        return torch.stack([tokens, target], dim=-1)


class ModularArithmetic(DatasetModel):
    r"""Implement modular arithmetic, a usual task to study generalization.

    ``input`` is the first number, the operator, the second number, ``=``,
    then blanks. ``target`` is blanks, except at the step of ``=``, where
    it is the result modulo ``modulus``. The two numbers are uniform in
    ``[0, modulus)``.

    The token 0 is the blank, 1 the operator, 2 is ``=`` and the number
    ``n`` is the token ``n + 3``. A batch needs ``length >= 4``.

    Args:
        modulus: The modulus, at least 2.
        operation: ``'add'``, ``'subtract'`` or ``'multiply'``.

    Raises:
        TypeError: if ``modulus`` is not an integer.
        ValueError: if an argument is not valid, or at sampling if
            ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import ModularArithmetic
    >>> ModularArithmetic(modulus=11).sample(2, length=4, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    def __init__(self, *, modulus: int = 97, operation: str = "add") -> None:
        validate_int(modulus, name="modulus")
        validate_ge(modulus, 2, name="modulus")
        if operation not in _OPERATIONS:
            msg = f"`operation` has to be one of {list(_OPERATIONS)} (received {operation!r})"
            raise ValueError(msg)
        super().__init__(modulus=int(modulus), operation=operation)

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        modulus = self._args["modulus"]
        variables = {
            "steps": Arange(),
            "numbers": Integer(0, modulus, shape=(2,)),
            "tokens": ModularTokens(modulus=modulus, operation=self._args["operation"])(
                "steps", "numbers"
            ),
            ct.INPUT: Select(0)("tokens"),
            ct.TARGET: Select(1)("tokens"),
        }
        return variables, [ct.INPUT, ct.TARGET]
