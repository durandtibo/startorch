from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.datasets.sequence import modular_arithmetic
from startorch.datasets.sequence.modular import ModularTokens

###################################
#     Tests for ModularTokens     #
###################################


@pytest.mark.parametrize(("operation", "result"), [("add", 2), ("subtract", 4), ("multiply", 2)])
def test_modular_tokens_operation(operation: str, result: int) -> None:
    output = ModularTokens(modulus=5, operation=operation).apply(
        torch.arange(5).view(1, 5), torch.tensor([[[3, 4]]]).expand(1, 5, 2)
    )
    # subtract: (3 - 4) % 5, multiply: 12 % 5, and the tokens start at 3
    assert objects_are_equal(
        output,
        torch.tensor([[[6, 0], [1, 0], [7, 0], [2, result + 3], [0, 0]]]),
    )


#######################################
#     Tests for modular_arithmetic     #
#######################################


def test_modular_arithmetic_result() -> None:
    batch = modular_arithmetic(modulus=11).sample(100, sizes={"time": 4}, rng=1)
    tokens = batch["input"]
    expected = (tokens[:, 0] - 3 + tokens[:, 2] - 3) % 11 + 3
    assert objects_are_equal(batch["target"][:, 3], expected)


def test_modular_arithmetic_length_too_short() -> None:
    with pytest.raises(ValueError, match=r"`length` has to be at least 4"):
        modular_arithmetic().sample(1, sizes={"time": 3})


def test_modular_arithmetic_incorrect_modulus() -> None:
    with pytest.raises(ValueError, match=r"modulus"):
        modular_arithmetic(modulus=1)


def test_modular_arithmetic_incorrect_operation() -> None:
    with pytest.raises(ValueError, match=r"`operation` has to be one of"):
        modular_arithmetic(operation="divide")
