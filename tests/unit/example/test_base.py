from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from coola.equality import objects_are_equal
from coola.factory.config import OBJECT_TARGET

from startorch.example import ExampleGenerator, FlatExampleGenerator, SwissRoll
from startorch.utils.seed import get_torch_generator

######################################
#     Tests for ExampleGenerator     #
######################################


def test_example_generator_resolve_dict() -> None:
    generator = ExampleGenerator.resolve({OBJECT_TARGET: "startorch.example.SwissRoll"})
    assert isinstance(generator, SwissRoll)


##########################################
#     Tests for FlatExampleGenerator     #
##########################################


class Count(FlatExampleGenerator):
    def _generate(
        self,
        num_examples: int,
        *,
        rng: torch.Generator | None,  # noqa: ARG002
    ) -> dict[str, torch.Tensor]:
        return {"a": torch.arange(num_examples), "b": torch.zeros(num_examples, 2)}


def test_flat_example_generator_generate() -> None:
    assert objects_are_equal(
        Count().generate((2, 3)),
        {"a": torch.tensor([[0, 1, 2], [3, 4, 5]]), "b": torch.zeros(2, 3, 2)},
    )


@pytest.mark.parametrize("size", [(0,), (2, 0), (0, 3)])
def test_flat_example_generator_generate_empty(size: tuple[int, ...]) -> None:
    assert Count().generate(size)["b"].shape == (*size, 2)


def test_flat_example_generator_passes_rng() -> None:
    rng = get_torch_generator(1)
    with patch.object(Count, "_generate", return_value={}) as generate:
        Count().generate((2, 3), rng=rng)
    generate.assert_called_once_with(6, rng=rng)


def test_flat_example_generator_abstract() -> None:
    with pytest.raises(TypeError, match=r"abstract"):
        FlatExampleGenerator()
