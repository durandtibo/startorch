r"""Contain the task of modular arithmetic."""

from __future__ import annotations

__all__ = ["modular_arithmetic", "modular_tokens"]

import torch
from coola.validation import validate_ge, validate_int

from startorch import constants as ct
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.datasets.sequence.utils import check_length
from startorch.laws import Integer
from startorch.ops import Select
from startorch.processes import Arange

# the tokens that are not numbers
_BLANK = 0
_OPERATOR = 1
_EQUALS = 2
_NUM_SPECIAL = 3

_OPERATIONS = {"add": torch.add, "subtract": torch.sub, "multiply": torch.mul}


def _infer_modular_tokens(*_variables: Var, modulus: int, **_: object) -> Var:
    r"""Describe the output of ``modular_tokens``.

    Returns:
        The description of the tokens of a step.
    """
    return Var("int", (2,), categories=modulus + _NUM_SPECIAL)


@op(infer=_infer_modular_tokens, axis="time")
def modular_tokens(
    steps: torch.Tensor, numbers: torch.Tensor, *, modulus: int, operation: str
) -> torch.Tensor:
    r"""Make the input and the target of
    modular arithmetic.

    The inputs are the time steps, of shape ``(num_examples, length)``,
    and the two numbers repeated over time, of shape
    ``(num_examples, length, 2)``. The output has the shape
    ``(num_examples, length, 2)``: input and target.

    Args:
        steps: The values described above.
        numbers: The values described above.
        modulus: The modulus.
        operation: ``'add'``, ``'subtract'`` or ``'multiply'``.

    Returns:
        The tokens.

    Example usage:

    ```pycon

    >>> from functools import partial
    >>> import torch
    >>> from startorch.datasets.sequence.modular import modular_tokens
    >>> op = partial(modular_tokens.apply, modulus=5, operation="add")
    >>> op(torch.arange(4).view(1, 4), torch.tensor([[[3, 4]]]).expand(1, 4, 2))[..., 0]
    tensor([[6, 1, 7, 2]])

    ```
    """
    check_length(steps.shape[1], 4)
    first, second = numbers[:, 0].unbind(dim=-1)
    result = _OPERATIONS[operation](first, second).remainder(modulus)
    tokens = steps.new_zeros(steps.shape)
    tokens[:, 0] = first + _NUM_SPECIAL
    tokens[:, 1] = _OPERATOR
    tokens[:, 2] = second + _NUM_SPECIAL
    tokens[:, 3] = _EQUALS
    target = steps.new_full(steps.shape, _BLANK)
    target[:, 3] = result + _NUM_SPECIAL
    return torch.stack([tokens, target], dim=-1)


@recipe(difficulty=("modulus",), budget_ms=5.0, defaults={"time": 100})
def modular_arithmetic(*, modulus: int = 97, operation: str = "add") -> Model:
    r"""Implement modular arithmetic, a usual task to study
    generalization.

    ``input`` is the first number, the operator, the second number, ``=``,
    then blanks. ``target`` is blanks, except at the step of ``=``, where
    it is the result modulo ``modulus``. The two numbers are uniform in
    ``[0, modulus)``.

    The token 0 is the blank, 1 the operator, 2 is ``=`` and the number
    ``n`` is the token ``n + 3``. A batch needs ``length >= 4``.

    Difficulty: ``modulus``.

    Args:
        modulus: The modulus, at least 2.
        operation: ``'add'``, ``'subtract'`` or ``'multiply'``.

    Raises:
        TypeError: if ``modulus`` is not an integer.
        ValueError: if an argument is not valid, or at sampling if
            ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import modular_arithmetic
    >>> modular_arithmetic(modulus=11).sample(2, sizes={"time": 4}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """
    validate_int(modulus, name="modulus")
    validate_ge(modulus, 2, name="modulus")
    if operation not in _OPERATIONS:
        msg = f"`operation` has to be one of {list(_OPERATIONS)} (received {operation!r})"
        raise ValueError(msg)
    modulus = int(modulus)
    variables = {
        "steps": Arange(),
        "numbers": Integer(0, modulus, shape=(2,)),
        "tokens": modular_tokens("steps", "numbers", modulus=modulus, operation=operation),
        ct.INPUT: Select(0)("tokens"),
        ct.TARGET: Select(1)("tokens"),
    }
    return Model(
        variables, outputs=[ct.INPUT, ct.TARGET], roles={"input": "input", "target": "target"}
    )
