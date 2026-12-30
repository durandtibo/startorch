from __future__ import annotations

from coola.factory.config import OBJECT_TARGET

from startorch.example import ExampleGenerator, SwissRoll

######################################
#     Tests for ExampleGenerator     #
######################################


def test_example_generator_resolve_dict() -> None:
    generator = ExampleGenerator.resolve({OBJECT_TARGET: "startorch.example.SwissRoll"})
    assert isinstance(generator, SwissRoll)
