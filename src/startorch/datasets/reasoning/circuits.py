r"""Contain the task of the evaluation of boolean circuits."""

from __future__ import annotations

__all__ = ["GATES", "boolean_circuit", "circuit_gates", "circuit_values", "circuit_wires"]

import torch
from coola.validation import validate_ge, validate_int

from startorch import constants as ct
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.laws import Uniform

GATES = ("false", "true", "and", "or", "xor", "not")
r"""The meaning of each code of a gate: the two inputs of a circuit,
then the operations."""

_AND, _OR, _XOR, _NOT = 2, 3, 4, 5


def _infer_circuit_gates(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``circuit_gates``.

    Returns:
        The description.
    """
    return Var("int", variables[0].shape, categories=len(GATES))


@op(infer=_infer_circuit_gates)
def circuit_gates(uniform: torch.Tensor, *, num_inputs: int) -> torch.Tensor:
    r"""Draw the code of each gate of circuits.

    Args:
        uniform: Values uniform in ``[0, 1)``, of shape
            ``(num_examples, num_nodes)``.
        num_inputs: The number of first nodes that are inputs.

    Returns:
        The codes of ``GATES``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.reasoning.circuits import circuit_gates
    >>> circuit_gates.apply(torch.tensor([[0.1, 0.9, 0.0, 0.99]]), num_inputs=2)
    tensor([[0, 1, 2, 5]])

    ```
    """
    # the clamps guard against a value rounded up to 1
    inputs = (uniform * 2).long().clamp(max=1)
    operations = (uniform * 4).long().clamp(max=3) + _AND
    steps = torch.arange(uniform.shape[1], device=uniform.device)
    return torch.where(steps < num_inputs, inputs, operations)


def _infer_circuit_wires(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``circuit_wires``.

    Returns:
        The description.
    """
    size = variables[0].shape[0]
    return Var("bool", (size, size))


@op(infer=_infer_circuit_wires)
def circuit_wires(uniform: torch.Tensor, gates: torch.Tensor, *, num_inputs: int) -> torch.Tensor:
    r"""Draw the wires of circuits: each ``not`` gate reads one earlier
    node, and each other gate two distinct earlier nodes.

    Args:
        uniform: Values uniform in ``[0, 1)``, of shape
            ``(num_examples, num_nodes, 2)``.
        gates: The codes of the gates, of shape
            ``(num_examples, num_nodes)``.
        num_inputs: The number of first nodes that are inputs, at least
            2.

    Returns:
        The boolean matrices of shape
            ``(num_examples, num_nodes, num_nodes)``, ``True`` at
            ``(i, j)`` if the node ``j`` reads the node ``i``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.reasoning.circuits import circuit_wires
    >>> wires = circuit_wires.apply(
    ...     torch.zeros(1, 3, 2), torch.tensor([[0, 1, 2]]), num_inputs=2
    ... )
    >>> wires[0, :, 2]
    tensor([ True,  True, False])

    ```
    """
    num_examples, num_nodes = gates.shape
    wires = torch.zeros(num_examples, num_nodes, num_nodes, dtype=torch.bool).to(gates.device)
    rows = torch.arange(num_examples, device=gates.device)
    for node in range(num_inputs, num_nodes):
        first = (uniform[:, node, 0] * node).long().clamp(max=node - 1)
        second = (uniform[:, node, 1] * (node - 1)).long().clamp(max=node - 2)
        # skip the first parent, so the two are distinct
        second = second + (second >= first).long()
        wires[rows, first, node] = True
        wires[rows, second, node] |= gates[:, node] != _NOT
    return wires


def _infer_circuit_values(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``circuit_values``.

    Returns:
        The description.
    """
    return Var("int", variables[0].shape, categories=2)


@op(infer=_infer_circuit_values)
def circuit_values(gates: torch.Tensor, wires: torch.Tensor) -> torch.Tensor:
    r"""Compute the value of each node of circuits.

    Args:
        gates: The codes of the gates, of shape
            ``(num_examples, num_nodes)``.
        wires: The wires, see ``circuit_wires``. A node only reads
            earlier nodes.

    Returns:
        The values, 0 or 1, of the shape of ``gates``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.reasoning.circuits import circuit_values
    >>> wires = torch.tensor([[[0, 0, 1], [0, 0, 1], [0, 0, 0]]]).bool()
    >>> circuit_values.apply(torch.tensor([[0, 1, 3]]), wires)
    tensor([[0, 1, 1]])

    ```
    """
    values = (gates == 1).long()
    for node in range(gates.shape[1]):
        gate = gates[:, node]
        read = wires[:, :, node]
        count = read.long().sum(dim=1)
        ones = (values * read.long()).sum(dim=1)
        for code, result in (
            (_AND, ones == count),
            (_OR, ones > 0),
            (_XOR, ones % 2 == 1),
            (_NOT, ones == 0),
        ):
            values[:, node] = torch.where(gate == code, result.long(), values[:, node])
    return values


@recipe(difficulty=("num_gates",), budget_ms=5.0)
def boolean_circuit(*, num_inputs: int = 4, num_gates: int = 8) -> Model:
    r"""Implement the evaluation of random boolean circuits.

    A circuit has ``num_inputs`` inputs followed by ``num_gates`` gates,
    each of which reads earlier nodes. The batch has the keys
    ``'gate'``, the code of each node, see ``GATES``, ``'adjacency'``,
    ``True`` at ``(i, j)`` if the node ``j`` reads the node ``i``, and
    ``'target'``, the value of each node: the intermediate results, and
    last the output of the circuit.

    Difficulty: ``num_gates``.

    Args:
        num_inputs: The number of inputs, at least 2.
        num_gates: The number of gates, at least 1.

    Raises:
        TypeError: if an argument is not an integer.
        ValueError: if an argument is too small.

    Example usage:

    ```pycon

    >>> from startorch.datasets.reasoning import boolean_circuit
    >>> batch = boolean_circuit(num_inputs=3, num_gates=4).sample(2, rng=1)
    >>> batch["gate"].shape, batch["target"].shape
    (torch.Size([2, 7]), torch.Size([2, 7]))

    ```
    """
    validate_int(num_inputs, name="num_inputs")
    validate_ge(num_inputs, 2, name="num_inputs")
    validate_int(num_gates, name="num_gates")
    validate_ge(num_gates, 1, name="num_gates")
    num_inputs, size = int(num_inputs), int(num_inputs) + int(num_gates)
    variables = {
        "choice": Uniform(shape=(size,)),
        "parents": Uniform(shape=(size, 2)),
        "gate": circuit_gates("choice", num_inputs=num_inputs),
        "adjacency": circuit_wires("parents", "gate", num_inputs=num_inputs),
        ct.TARGET: circuit_values("gate", "adjacency"),
    }
    return Model(
        variables,
        outputs=["gate", "adjacency", ct.TARGET],
        roles={"gate": "input", "adjacency": "input", "target": "target"},
    )
