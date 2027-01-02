from __future__ import annotations

import math
from functools import partial
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.core import Constant
from startorch.datasets.tabular import (
    circles_classification,
    moons_classification,
    s_curve,
    spirals_classification,
    swiss_roll,
)
from startorch.datasets.tabular.geometry import (
    _make_circle_point,
    _make_moon_point,
    _make_spiral_point,
)

if TYPE_CHECKING:
    from collections.abc import Callable


#######################################
#     Tests for geometry datasets     #
#######################################


def test_circles_batch() -> None:
    batch = circles_classification().sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.int64),
        "feature": (torch.Size([4, 2]), torch.float32),
    }


def test_circles_no_example() -> None:
    assert circles_classification().sample(0, rng=1)["target"].shape[0] == 0


def test_circles_same_seed() -> None:
    model = circles_classification()
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_circles_different_seeds() -> None:
    model = circles_classification()
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_circles_config_round_trip() -> None:
    model = circles_classification()
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_moons_batch() -> None:
    batch = moons_classification().sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.int64),
        "feature": (torch.Size([4, 2]), torch.float32),
    }


def test_moons_no_example() -> None:
    assert moons_classification().sample(0, rng=1)["target"].shape[0] == 0


def test_moons_same_seed() -> None:
    model = moons_classification()
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_moons_different_seeds() -> None:
    model = moons_classification()
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_moons_config_round_trip() -> None:
    model = moons_classification()
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_spirals_batch() -> None:
    batch = spirals_classification().sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.int64),
        "feature": (torch.Size([4, 2]), torch.float32),
    }


def test_spirals_no_example() -> None:
    assert spirals_classification().sample(0, rng=1)["target"].shape[0] == 0


def test_spirals_same_seed() -> None:
    model = spirals_classification()
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_spirals_different_seeds() -> None:
    model = spirals_classification()
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_spirals_config_round_trip() -> None:
    model = spirals_classification()
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_scurve_batch() -> None:
    batch = s_curve().sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.float32),
        "feature": (torch.Size([4, 3]), torch.float32),
    }


def test_scurve_no_example() -> None:
    assert s_curve().sample(0, rng=1)["target"].shape[0] == 0


def test_scurve_same_seed() -> None:
    model = s_curve()
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_scurve_different_seeds() -> None:
    model = s_curve()
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_scurve_config_round_trip() -> None:
    model = s_curve()
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_swissroll_batch() -> None:
    batch = swiss_roll().sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.float32),
        "feature": (torch.Size([4, 3]), torch.float32),
    }


def test_swissroll_no_example() -> None:
    assert swiss_roll().sample(0, rng=1)["target"].shape[0] == 0


def test_swissroll_same_seed() -> None:
    model = swiss_roll()
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_swissroll_different_seeds() -> None:
    model = swiss_roll()
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_swissroll_config_round_trip() -> None:
    model = swiss_roll()
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_swissroll_hole_batch() -> None:
    batch = swiss_roll(hole=True).sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.float32),
        "feature": (torch.Size([4, 3]), torch.float32),
    }


def test_swissroll_hole_no_example() -> None:
    assert swiss_roll(hole=True).sample(0, rng=1)["target"].shape[0] == 0


def test_swissroll_hole_same_seed() -> None:
    model = swiss_roll(hole=True)
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_swissroll_hole_different_seeds() -> None:
    model = swiss_roll(hole=True)
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_swissroll_hole_config_round_trip() -> None:
    model = swiss_roll(hole=True)
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_circles_radius() -> None:
    batch = circles_classification(factor=0.5).sample(100, rng=1)
    assert torch.allclose(batch["feature"].norm(dim=1), 1.0 - 0.5 * batch["target"])


def test_circles_ratio() -> None:
    target = circles_classification(ratio=1.0).sample(100, rng=1)["target"]
    assert target.sum().item() == 0


def test_moons_first_half_circle() -> None:
    feature = moons_classification(ratio=1.0).sample(100, rng=1)["feature"]
    assert torch.allclose(feature.norm(dim=1), torch.ones(100))


def test_moons_second_half_circle() -> None:
    feature = moons_classification(ratio=0.0).sample(100, rng=1)["feature"]
    assert torch.allclose((feature - torch.tensor([1.0, 0.5])).norm(dim=1), torch.ones(100))


def test_spirals_opposite_classes() -> None:
    first = spirals_classification(ratio=1.0).sample(10, rng=1)["feature"]
    second = spirals_classification(ratio=0.0).sample(10, rng=1)["feature"]
    assert torch.allclose(first, -second)


def test_scurve_features() -> None:
    batch = s_curve().sample(100, rng=1)
    t = batch["target"]
    assert torch.allclose(batch["feature"][:, 2], t.sign() * (t.cos() - 1.0))


def test_swissroll_features() -> None:
    batch = swiss_roll().sample(100, rng=1)
    assert torch.allclose(batch["feature"][:, [0, 2]].norm(dim=1), batch["target"])


def test_swissroll_spin() -> None:
    target = swiss_roll(spin=1.0).sample(100, rng=1)["target"]
    assert bool(((target >= math.pi) & (target <= 3 * math.pi)).all())


def test_swissroll_noise() -> None:
    model = swiss_roll(noise_std=1.0)
    batch = model.sample(1000, rng=1)
    radius = batch["feature"][:, [0, 2]].norm(dim=1)
    assert (radius - batch["target"]).std().item() == pytest.approx(1.0, abs=0.1)


def test_circles_incorrect_factor() -> None:
    with pytest.raises(ValueError, match=r"factor"):
        circles_classification(factor=1.0)


def test_circles_incorrect_ratio() -> None:
    with pytest.raises(ValueError, match=r"ratio"):
        circles_classification(ratio=1.5)


def test_moons_incorrect_noise() -> None:
    with pytest.raises(ValueError, match=r"noise_std"):
        moons_classification(noise_std=-1.0)


def test_spirals_incorrect_turns() -> None:
    with pytest.raises(ValueError, match=r"num_turns"):
        spirals_classification(num_turns=0.0)


def test_scurve_incorrect_noise() -> None:
    with pytest.raises(ValueError, match=r"noise_std"):
        s_curve(noise_std=-1.0)


def test_swissroll_incorrect_hole() -> None:
    with pytest.raises(TypeError, match=r"hole"):
        swiss_roll(hole=1)


def test_swissroll_incorrect_spin() -> None:
    with pytest.raises(ValueError, match=r"spin"):
        swiss_roll(spin=0.0)


def test_swissroll_spin_with_hole() -> None:
    with pytest.raises(ValueError, match=r"hole"):
        swiss_roll(spin=1.0, hole=True)


#################################
#     Tests for _make_point     #
#################################


@pytest.mark.parametrize(
    ("make_point", "target", "position", "point"),
    [
        (partial(_make_circle_point, factor=0.8), 1.0, 0.25, [0.0, 0.8]),
        (_make_moon_point, 1.0, 0.5, [1.0, -0.5]),
        (partial(_make_spiral_point, num_turns=1.5), 0.0, 0.5, [0.0, -0.5]),
    ],
)
def test_make_point(make_point: Callable, target: float, position: float, point: list) -> None:
    coordinates = make_point(Constant(target), Constant(position))
    values = torch.cat([value.sample(1, rng=1) for value in coordinates])
    assert objects_are_allclose(values, torch.tensor(point), atol=1e-6)
