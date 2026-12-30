from __future__ import annotations

import torch
from coola.equality import objects_are_equal

from startorch.tensor import RandUniform
from startorch.tensor.transformer import Clamp
from startorch.transition import Diagonal, TensorTransitionGenerator, Transform
from startorch.utils.seed import get_torch_generator

##################################################
#     Tests for TransformTransitionGenerator     #
##################################################


def test_transform_str() -> None:
    assert str(Transform(generator=Diagonal(), transformer=Clamp(min=0.0, max=0.5))).startswith(
        "TransformTransitionGenerator("
    )


def test_transform_generate() -> None:
    assert objects_are_equal(
        Transform(generator=Diagonal(), transformer=Clamp(min=0.0, max=0.5)).generate(n=6),
        torch.tensor(
            [
                [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.5, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.5, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
            ]
        ),
    )


def test_transform_generate_same_random_seed() -> None:
    generator = Transform(
        generator=TensorTransitionGenerator(generator=RandUniform()),
        transformer=Clamp(min=0.0, max=0.5),
    )
    assert objects_are_equal(
        generator.generate(n=9, rng=get_torch_generator(1)),
        generator.generate(n=9, rng=get_torch_generator(1)),
    )


def test_transform_generate_different_random_seeds() -> None:
    generator = Transform(
        generator=TensorTransitionGenerator(generator=RandUniform()),
        transformer=Clamp(min=0.0, max=0.5),
    )
    assert not objects_are_equal(
        generator.generate(n=9, rng=get_torch_generator(1)),
        generator.generate(n=9, rng=get_torch_generator(2)),
    )
