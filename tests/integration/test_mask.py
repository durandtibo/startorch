r"""Contract test of the padding mask: every combinator and transformer,
given a padded batch, keeps the mask ``True`` on the first steps or
raises."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.random import make_torch_generator

from startorch import compose, example, tensor, transformer
from tests.integration.test_smoke import EXAMPLE_TRANSFORMERS, make

if TYPE_CHECKING:
    from startorch.core import Generator

SIZE = (8, 6)


# The lengths of the 8 sequences of at most 6 steps.
LENGTHS = torch.tensor([6, 5, 4, 3, 2, 1, 0, 6])


def masked() -> Generator:
    values = torch.arange(48.0).view(8, 6)
    mask = torch.arange(6) < LENGTHS.unsqueeze(1)
    return compose.Vanilla({"a": values, "b": values, "time": values, "mask": mask})


def is_prefix(mask: torch.Tensor) -> bool:
    return bool((mask.int().diff(dim=1) <= 0).all())


@pytest.mark.parametrize(
    "generator",
    [
        masked(),
        compose.Choice([masked(), masked()]),
        compose.Merge([masked(), masked()]),
        compose.Transform(masked(), transformer.Remove(["a"])),
        compose.Union([masked(), example.Graph({"c": tensor.Uniform()})]),
    ],
    ids=lambda generator: type(generator).__name__,
)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_combinator_keeps_mask_a_prefix(generator: Generator, seed: int) -> None:
    batch = generator.generate(SIZE, rng=make_torch_generator(seed))
    assert is_prefix(batch["mask"])


def test_variable_length_keeps_mask_a_prefix() -> None:
    batch = compose.VariableLength(masked(), seq_len=3).generate((8,))
    assert is_prefix(batch["mask"])


def test_periodic_raises_with_mask() -> None:
    with pytest.raises(ValueError, match=r"mask"):
        compose.Periodic(masked(), period=2)


@pytest.mark.parametrize("name", EXAMPLE_TRANSFORMERS)
def test_transformer_keeps_mask_a_prefix(name: str) -> None:
    mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
    data = {"a": torch.ones(2, 4), "b": torch.ones(2, 4), "mask": mask}
    if name == "transformer.LabelNoise":
        data["a"] = torch.ones(2, 4, dtype=torch.long)
    output = make(EXAMPLE_TRANSFORMERS, name).transform(data, rng=make_torch_generator(1))
    # a transformer that removes the mask keeps no promise on it
    assert is_prefix(output.get("mask", mask))
