from __future__ import annotations

import math

import pytest
from coola.random import make_torch_generator

from startorch.example.tabular import SCurve

############################
#     Tests for SCurve     #
############################


def test_s_curve_repr() -> None:
    assert repr(SCurve()) == "SCurve(noise_std=0.0)"


@pytest.mark.parametrize("size", [(8,), (2, 3), (0,)])
def test_s_curve_generate_shape(size: tuple[int, ...]) -> None:
    batch = SCurve().generate(size)
    assert {key: value.shape for key, value in batch.items()} == {
        "target": size,
        "feature": (*size, 3),
    }


def test_s_curve_generate_on_the_curve() -> None:
    batch = SCurve().generate((100,), rng=make_torch_generator(1))
    assert batch["feature"][:, 0].allclose(batch["target"].sin())


def test_s_curve_generate_target_range() -> None:
    target = SCurve().generate((1000,), rng=make_torch_generator(1))["target"]
    assert target.abs().max().item() <= 1.5 * math.pi


def test_s_curve_incorrect_noise_std() -> None:
    with pytest.raises(ValueError, match=r"noise_std"):
        SCurve(noise_std=-1.0)
