r"""Contain the program, the instructions that a plan is lowered to.

The names, the descriptions and the random streams of a plan are resolved
when it is lowered, so running a program only calls tensor functions, as
many times as needed, such as in the loop of a recurrence.
"""

from __future__ import annotations

__all__ = ["Instruction", "Program"]

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import torch


class Instruction(NamedTuple):
    r"""Describe one computation of a program.

    Attributes:
        function: The function, which takes the values of the slots of
            ``inputs`` and returns the value of the slot of ``output``.
            It must not modify them.
        inputs: The slots that the function reads.
        output: The slot that it writes.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.program import Instruction
    >>> Instruction(torch.neg, (0,), 1).output
    1

    ```
    """

    function: Callable[..., torch.Tensor]
    inputs: tuple[int, ...]
    output: int


class Program:
    r"""Implement a list of instructions on numbered slots.

    Args:
        num_slots: The number of slots.
        constants: The values of the slots that never change.
        instructions: The instructions, each one after the ones that
            write the slots that it reads.
        prepare: A function called at the start of each run, or ``None``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.program import Instruction, Program
    >>> program = Program(3, {1: torch.tensor(1.0)}, [Instruction(torch.add, (0, 1), 2)])
    >>> program({0: torch.tensor(2.0)})[2]
    tensor(3.)

    ```
    """

    def __init__(
        self,
        num_slots: int,
        constants: Mapping[int, torch.Tensor],
        instructions: Sequence[Instruction],
        *,
        prepare: Callable[[], None] | None = None,
    ) -> None:
        self._slots: list = [None] * num_slots
        for slot, value in constants.items():
            self._slots[slot] = value
        self._constants = dict(constants)
        self._instructions = tuple(instructions)
        self._prepare = prepare

    @property
    def constants(self) -> dict[int, torch.Tensor]:
        r"""The values of the slots that never change."""
        return dict(self._constants)

    @property
    def instructions(self) -> tuple[Instruction, ...]:
        r"""The instructions."""
        return self._instructions

    def __call__(self, given: Mapping[int, torch.Tensor]) -> list[torch.Tensor]:
        r"""Run the instructions.

        Args:
            given: The values of some slots. An instruction of one of
                these slots must not be in the program.

        Returns:
            The value of each slot, ``None`` for the ones that have
                none. The values must not be modified.
        """
        if self._prepare is not None:
            self._prepare()
        values = self._slots.copy()
        for slot, value in given.items():
            values[slot] = value
        for function, inputs, output in self._instructions:
            values[output] = function(*[values[i] for i in inputs])
        return values
