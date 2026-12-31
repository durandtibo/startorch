from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.mechanism import Linear, Mechanism

###############################
#     Tests for Mechanism     #
###############################


class Double(Mechanism):
    def _apply(self, inputs: torch.Tensor, *, rng: torch.Generator | None) -> torch.Tensor:
        del rng  # unused: part of the signature of the base class
        return inputs * 2


def test_mechanism_apply() -> None:
    assert objects_are_equal(Double().apply(torch.ones(2, 3)), torch.full((2, 3), 2.0))


def test_mechanism_apply_scalar() -> None:
    with pytest.raises(ValueError, match=r"at least 1 dimension"):
        Double().apply(torch.tensor(1.0))


def test_mechanism_resolve_configuration() -> None:
    mechanism = Mechanism.resolve(
        {"_target_": "startorch.mechanism.Linear", "in_size": 2, "out_size": 1}
    )
    assert isinstance(mechanism, Linear)


def test_mechanism_resolve_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"Mechanism"):
        Mechanism.resolve({"_target_": "startorch.tensor.Uniform"})
