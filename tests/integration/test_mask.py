r"""Contract test of the padding mask: every combinator and corruption,
given a padded batch, keeps the mask ``True`` on the first steps or
raises."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.random import make_torch_generator

from startorch import compose, op, tensor

if TYPE_CHECKING:
    from startorch.core import Generator, Op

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
        compose.Graph(sources=[masked()], outputs=["b", "mask"]),
        compose.Graph({"c": tensor.Uniform()}, sources=[masked()]),
        compose.Graph({"a": compose.Node(["a"], op.Neg())}, sources=[masked()]),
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


@pytest.mark.parametrize(
    "operation",
    [op.MissingValues(1.0), op.Outliers(1.0, 5.0), op.BlockMissing(1, 1), op.Quantize(3.0)],
    ids=lambda operation: type(operation).__name__,
)
def test_corruption_keeps_padding(operation: Op) -> None:
    extra = ["flag"] if operation.num_outputs == 2 else []
    graph = compose.Graph({"a": compose.Node(["a"], operation, extra=extra)}, sources=[masked()])
    batch = graph.generate(SIZE, rng=1)
    assert torch.equal(batch["a"][~batch["mask"]], batch["b"][~batch["mask"]])


@pytest.mark.parametrize("noise", [1.0, compose.Map(op.Cumsum(), [1.0])])
def test_noise_keeps_padding(noise: float | Generator) -> None:
    graph = compose.Graph({"a": compose.Node(["a"], op.Add(), noise=noise)}, sources=[masked()])
    batch = graph.generate(SIZE, rng=1)
    assert torch.equal(batch["a"][~batch["mask"]], batch["b"][~batch["mask"]])
