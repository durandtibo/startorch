from __future__ import annotations

import torch
from coola.equality import objects_are_equal

from startorch.core.program import Instruction, Program

#############################
#     Tests for Program     #
#############################


def test_program_instructions() -> None:
    instructions = (Instruction(torch.neg, (0,), 1),)
    assert Program(2, {}, list(instructions)).instructions == instructions


def test_program_run() -> None:
    program = Program(
        4,
        {1: torch.tensor(1.0)},
        [Instruction(torch.add, (0, 1), 2), Instruction(torch.neg, (2,), 3)],
    )
    assert objects_are_equal(
        program({0: torch.tensor(2.0)}),
        [torch.tensor(2.0), torch.tensor(1.0), torch.tensor(3.0), torch.tensor(-3.0)],
    )


def test_program_empty_slot() -> None:
    assert Program(1, {}, [])({}) == [None]


def test_program_given_replaces_a_constant() -> None:
    assert Program(1, {0: torch.tensor(1.0)}, [])({0: torch.tensor(2.0)})[0] == 2.0


def test_program_does_not_keep_values_between_runs() -> None:
    program = Program(1, {}, [])
    program({0: torch.tensor(1.0)})
    assert program({}) == [None]


def test_program_prepare_is_called_at_each_run() -> None:
    calls: list[int] = []
    program = Program(0, {}, [], prepare=lambda: calls.append(1))
    program({})
    program({})
    assert len(calls) == 2


def test_program_constants() -> None:
    program = Program(2, {1: torch.tensor(1.0)}, [])
    assert objects_are_equal(program.constants, {1: torch.tensor(1.0)})
