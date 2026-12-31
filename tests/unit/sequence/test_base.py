from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.sequence import SequenceGenerator

#######################################
#     Tests for SequenceGenerator     #
#######################################


class Zeros(SequenceGenerator):
    def _generate(
        self,
        size: tuple[int, ...],
        *,
        rng: torch.Generator | None,
    ) -> torch.Tensor:
        del rng  # unused: part of the signature of the base class
        return torch.zeros(size)


@pytest.mark.parametrize("size", [(2, 3), (2, 3, 4), (0, 3), (2, 0)])
def test_sequence_generator_generate(size: tuple[int, ...]) -> None:
    assert objects_are_equal(Zeros().generate(size), torch.zeros(size))


@pytest.mark.parametrize("size", [(), (4,)])
def test_sequence_generator_generate_not_enough_dimensions(size: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"at least 2 dimension"):
        Zeros().generate(size)


def test_sequence_generator_abstract() -> None:
    with pytest.raises(TypeError, match=r"abstract"):
        SequenceGenerator()
