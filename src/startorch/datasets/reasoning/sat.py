r"""Contain the task of the satisfiability of random boolean formulas."""

from __future__ import annotations

__all__ = ["k_sat", "random_clauses", "solve_sat"]

import torch
from coola.validation import validate_ge, validate_int, validate_le

from startorch import constants as ct
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.laws import Integer, Uniform
from startorch.ops import Select

# the solver tries all the assignments
_MAX_VARIABLES = 16


def _infer_random_clauses(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``random_clauses``.

    Returns:
        The description.
    """
    return Var("int", variables[1].shape)


@op(infer=_infer_random_clauses)
def random_clauses(uniform: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    r"""Draw the clauses of formulas, each on distinct variables.

    Args:
        uniform: Values uniform in ``[0, 1)``, of shape
            ``(num_examples, num_clauses, num_variables)``.
        signs: 1 for a negated literal and 0 otherwise, of shape
            ``(num_examples, num_clauses, k)``.

    Returns:
        The literals, of the shape of ``signs``: ``v + 1`` for the
            variable ``v``, negated for its negation.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.reasoning.sat import random_clauses
    >>> random_clauses.apply(torch.tensor([[[0.9, 0.1, 0.5]]]), torch.tensor([[[0, 1]]]))
    tensor([[[ 2, -3]]])

    ```
    """
    variables = uniform.argsort(dim=-1)[..., : signs.shape[-1]] + 1
    return torch.where(signs == 1, -variables, variables)


def _infer_solve_sat(*_variables: Var, num_variables: int, **_: object) -> Var:
    r"""Describe the output of ``solve_sat``.

    Returns:
        The description.
    """
    return Var("int", (num_variables + 1,), categories=2)


@op(infer=_infer_solve_sat)
def solve_sat(clauses: torch.Tensor, *, num_variables: int) -> torch.Tensor:
    r"""Solve formulas in conjunctive normal form by trying all the
    assignments.

    Args:
        clauses: The literals, of shape
            ``(num_examples, num_clauses, k)``, see ``random_clauses``.
        num_variables: The number of variables.

    Returns:
        A tensor of shape ``(num_examples, num_variables + 1)``: 1 if
            the formula is satisfiable and 0 otherwise, then the first
            satisfying assignment in the lexicographic order, or zeros.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.reasoning.sat import solve_sat
    >>> solve_sat.apply(torch.tensor([[[1, 2], [-1, -1]]]), num_variables=2)
    tensor([[1, 0, 1]])

    ```
    """
    numbers = torch.arange(2**num_variables, device=clauses.device)
    powers = torch.arange(num_variables - 1, -1, -1, device=clauses.device)
    assignments = ((numbers.unsqueeze(1) >> powers) & 1).bool()
    satisfied = torch.ones(len(clauses), len(numbers), dtype=torch.bool).to(clauses.device)
    # one clause at a time, so the memory does not grow with the number of clauses
    for clause in clauses.unbind(dim=1):
        values = assignments[:, clause.abs() - 1] ^ (clause < 0)
        satisfied &= values.any(dim=-1).T
    found = satisfied.any(dim=1)
    first = satisfied.long().argmax(dim=1)
    solution = assignments[first].long() * found.unsqueeze(1).long()
    return torch.cat([found.long().unsqueeze(1), solution], dim=1)


@recipe(difficulty=("num_variables", "num_clauses"), budget_ms=25.0)
def k_sat(*, num_variables: int = 8, num_clauses: int = 34, k: int = 3) -> Model:
    r"""Implement the satisfiability of random formulas in conjunctive
    normal form, with ``k`` distinct variables by clause.

    The batch has the keys ``'clauses'``, of shape
    ``(num_examples, num_clauses, k)``, where ``v + 1`` is the variable
    ``v`` and ``-(v + 1)`` its negation, ``'target'``, 1 if the formula is
    satisfiable, and ``'solution'``, the first satisfying assignment in
    the lexicographic order, or zeros. The hardest formulas with 3
    variables by clause have about 4.3 clauses by variable.

    Difficulty: ``num_variables``, and ``num_clauses / num_variables``
    close to 4.3 for ``k=3``.

    Args:
        num_variables: The number of variables, at most 16.
        num_clauses: The number of clauses, at least 1.
        k: The number of variables of a clause, in
            ``[1, num_variables]``.

    Raises:
        TypeError: if an argument is not an integer.
        ValueError: if an argument is not in its range.

    Example usage:

    ```pycon

    >>> from startorch.datasets.reasoning import k_sat
    >>> batch = k_sat(num_variables=5, num_clauses=10).sample(2, rng=1)
    >>> batch["clauses"].shape, batch["target"].shape, batch["solution"].shape
    (torch.Size([2, 10, 3]), torch.Size([2]), torch.Size([2, 5]))

    ```
    """
    for name, value in (("num_variables", num_variables), ("num_clauses", num_clauses), ("k", k)):
        validate_int(value, name=name)
        validate_ge(value, 1, name=name)
    validate_le(num_variables, _MAX_VARIABLES, name="num_variables")
    validate_le(k, num_variables, name="k")
    num_variables, num_clauses, k = int(num_variables), int(num_clauses), int(k)
    variables = {
        "order": Uniform(shape=(num_clauses, num_variables)),
        "signs": Integer(0, 2, shape=(num_clauses, k)),
        "clauses": random_clauses("order", "signs"),
        "answer": solve_sat("clauses", num_variables=num_variables),
        ct.TARGET: Select(0)("answer"),
        "solution": _assignment("answer"),
    }
    return Model(
        variables,
        outputs=["clauses", ct.TARGET, "solution"],
        roles={"clauses": "input", "target": "target", "solution": "target"},
    )


def _infer_assignment(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``_assignment``.

    Returns:
        The description.
    """
    return Var("int", (variables[0].shape[0] - 1,), categories=2)


@op(infer=_infer_assignment)
def _assignment(answer: torch.Tensor) -> torch.Tensor:
    r"""Get the assignment of the answers of ``solve_sat``.

    Args:
        answer: The answers.

    Returns:
        The assignments.
    """
    return answer[:, 1:]
