from __future__ import annotations

from startorch.example import Fields, VariableLength
from startorch.tensor import Integer
from startorch.utils.seed import get_torch_generator

####################################
#     Tests for VariableLength     #
####################################


def test_variable_length_generate_constant() -> None:
    assert VariableLength(Fields({"a": 1.0}), seq_len=3).generate((2,))["a"].shape == (2, 3)


def test_variable_length_generate_sampled() -> None:
    generator = VariableLength(Fields({"a": 1.0}), seq_len=Integer(2, 5))
    batch = generator.generate((2,), rng=get_torch_generator(1))
    assert 2 <= batch["a"].shape[1] < 5
