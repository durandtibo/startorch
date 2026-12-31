from __future__ import annotations

import pytest
from coola.random import make_torch_generator

from startorch.compose import VariableLength
from startorch.example import Fields
from startorch.tensor import Integer, Uniform

####################################
#     Tests for VariableLength     #
####################################


def test_variable_length_generate_constant() -> None:
    assert VariableLength(Fields({"a": 1.0}), seq_len=3).generate((2,))["a"].shape == (2, 3)


def test_variable_length_generate_sampled() -> None:
    generator = VariableLength(Fields({"a": 1.0}), seq_len=Integer(2, 5))
    batch = generator.generate((2,), rng=make_torch_generator(1))
    assert 2 <= batch["a"].shape[1] < 5


def test_variable_length_negative_constant() -> None:
    with pytest.raises(ValueError, match=r"`seq_len` values have to be greater or equal to 0"):
        VariableLength(Fields({"value": 1.0}), seq_len=-1)


def test_variable_length_fractional_sampled_length() -> None:
    generator = VariableLength(Fields({"value": 1.0}), seq_len=Uniform(1.2, 1.8))
    with pytest.raises(ValueError, match=r"`seq_len` values have to be integers"):
        generator.generate((2,))


def test_variable_length_tensor() -> None:
    assert VariableLength(Uniform(), seq_len=3).generate((2,)).shape == (2, 3)
