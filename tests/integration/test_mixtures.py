r"""Test that the output of a mixture does not depend on the draws."""

from __future__ import annotations

import pytest
import torch
from coola.random import make_torch_generator

from startorch import compose, tensor as t


def test_tensor_choice_stable_dtype() -> None:
    generator = compose.Choice([t.Integer(0, 2), t.Uniform()])
    dtypes = {generator.generate((2,), rng=make_torch_generator(seed)).dtype for seed in range(50)}
    assert dtypes == {torch.float32}


def test_example_choice_stable_dtype() -> None:
    generator = compose.Choice(
        [compose.Graph({"a": t.Integer(0, 2)}), compose.Graph({"a": t.Uniform()})]
    )
    dtypes = {
        generator.generate((2,), rng=make_torch_generator(seed))["a"].dtype for seed in range(50)
    }
    assert dtypes == {torch.float32}


def test_example_choice_different_keys_always_raise() -> None:
    generators = [compose.Graph({"a": t.Uniform()}), compose.Graph({"b": t.Uniform()})]
    with pytest.raises(KeyError, match=r"different keys"):
        compose.Choice(generators, weights=[1.0, 1e-9])
