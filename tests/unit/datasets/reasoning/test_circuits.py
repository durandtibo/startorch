from __future__ import annotations

import pytest
import torch

from startorch.datasets.reasoning import boolean_circuit
from startorch.datasets.reasoning.circuits import circuit_gates, circuit_values, circuit_wires

###################################
#     Tests for circuit_gates     #
###################################


def test_circuit_gates_ranges() -> None:
    uniform = torch.rand(8, 10, generator=torch.Generator().manual_seed(0))
    gates = circuit_gates.apply(uniform, num_inputs=4)
    assert torch.cat([gates[:, :4] <= 1, gates[:, 4:] >= 2], dim=1).all()


###################################
#     Tests for circuit_wires     #
###################################


@pytest.mark.parametrize(("code", "count"), [(2, 2), (5, 1)])
def test_circuit_wires_number_of_parents(code: int, count: int) -> None:
    uniform = torch.rand(8, 5, 2, generator=torch.Generator().manual_seed(0))
    gates = torch.tensor([0, 1, code, code, code]).expand(8, 5)
    wires = circuit_wires.apply(uniform, gates, num_inputs=2)
    assert torch.all(wires.long().sum(dim=1)[:, 2:] == count)


####################################
#     Tests for circuit_values     #
####################################


@pytest.mark.parametrize(("code", "expected"), [(2, 0), (3, 1), (4, 1)])
def test_circuit_values_two_inputs(code: int, expected: int) -> None:
    wires = torch.tensor([[[0, 0, 1], [0, 0, 1], [0, 0, 0]]]).bool()
    assert circuit_values.apply(torch.tensor([[0, 1, code]]), wires)[0, 2].item() == expected


def test_circuit_values_not() -> None:
    wires = torch.tensor([[[0, 1], [0, 0]]]).bool()
    assert circuit_values.apply(torch.tensor([[0, 5]]), wires).tolist() == [[0, 1]]


#####################################
#     Tests for boolean_circuit     #
#####################################


def test_boolean_circuit_wires_go_forward() -> None:
    wires = boolean_circuit().sample(16, rng=1)["adjacency"]
    assert torch.equal(wires, wires.triu(1))


@pytest.mark.parametrize(("name", "value"), [("num_inputs", 1), ("num_gates", 0)])
def test_boolean_circuit_incorrect(name: str, value: int) -> None:
    with pytest.raises(ValueError, match=name):
        boolean_circuit(**{name: value})
