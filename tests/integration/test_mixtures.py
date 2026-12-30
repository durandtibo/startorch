r"""Test that the output of a mixture does not depend on the draws."""

from __future__ import annotations

import pytest
import torch

from startorch import example as e, tensor as t
from startorch.utils.seed import get_torch_generator


def test_tensor_choice_stable_dtype() -> None:
    generator = t.Choice([t.Integer(0, 2), t.Uniform()])
    dtypes = {generator.generate((2,), rng=get_torch_generator(seed)).dtype for seed in range(50)}
    assert dtypes == {torch.float32}


def test_example_choice_stable_dtype() -> None:
    generator = e.Choice([e.Fields({"a": t.Integer(0, 2)}), e.Fields({"a": t.Uniform()})])
    dtypes = {
        generator.generate((2,), rng=get_torch_generator(seed))["a"].dtype for seed in range(50)
    }
    assert dtypes == {torch.float32}


@pytest.mark.parametrize("seed", range(20))
def test_example_choice_different_keys_always_raise(seed: int) -> None:
    generator = e.Choice(
        [e.Fields({"a": t.Uniform()}), e.Fields({"b": t.Uniform()})], weights=[1.0, 1e-9]
    )
    with pytest.raises(KeyError, match=r"different keys"):
        generator.generate((2,), rng=get_torch_generator(seed))
