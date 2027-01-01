from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.core import Constant
from startorch.datasets.tabular import (
    CirclesClassification,
    MoonsClassification,
    SCurve,
    SpiralsClassification,
    SwissRoll,
)

if TYPE_CHECKING:
    from startorch.datasets.base import DatasetModel


#######################################
#     Tests for geometry datasets     #
#######################################


def test_circles_batch() -> None:
    batch = CirclesClassification().sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.int64),
        "feature": (torch.Size([4, 2]), torch.float32),
    }


def test_circles_no_example() -> None:
    assert CirclesClassification().sample(0, rng=1)["target"].shape[0] == 0


def test_circles_same_seed() -> None:
    model = CirclesClassification()
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_circles_different_seeds() -> None:
    model = CirclesClassification()
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_circles_config_round_trip() -> None:
    model = CirclesClassification()
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_moons_batch() -> None:
    batch = MoonsClassification().sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.int64),
        "feature": (torch.Size([4, 2]), torch.float32),
    }


def test_moons_no_example() -> None:
    assert MoonsClassification().sample(0, rng=1)["target"].shape[0] == 0


def test_moons_same_seed() -> None:
    model = MoonsClassification()
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_moons_different_seeds() -> None:
    model = MoonsClassification()
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_moons_config_round_trip() -> None:
    model = MoonsClassification()
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_spirals_batch() -> None:
    batch = SpiralsClassification().sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.int64),
        "feature": (torch.Size([4, 2]), torch.float32),
    }


def test_spirals_no_example() -> None:
    assert SpiralsClassification().sample(0, rng=1)["target"].shape[0] == 0


def test_spirals_same_seed() -> None:
    model = SpiralsClassification()
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_spirals_different_seeds() -> None:
    model = SpiralsClassification()
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_spirals_config_round_trip() -> None:
    model = SpiralsClassification()
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_scurve_batch() -> None:
    batch = SCurve().sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.float32),
        "feature": (torch.Size([4, 3]), torch.float32),
    }


def test_scurve_no_example() -> None:
    assert SCurve().sample(0, rng=1)["target"].shape[0] == 0


def test_scurve_same_seed() -> None:
    model = SCurve()
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_scurve_different_seeds() -> None:
    model = SCurve()
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_scurve_config_round_trip() -> None:
    model = SCurve()
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_swissroll_batch() -> None:
    batch = SwissRoll().sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.float32),
        "feature": (torch.Size([4, 3]), torch.float32),
    }


def test_swissroll_no_example() -> None:
    assert SwissRoll().sample(0, rng=1)["target"].shape[0] == 0


def test_swissroll_same_seed() -> None:
    model = SwissRoll()
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_swissroll_different_seeds() -> None:
    model = SwissRoll()
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_swissroll_config_round_trip() -> None:
    model = SwissRoll()
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_swissroll_hole_batch() -> None:
    batch = SwissRoll(hole=True).sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.float32),
        "feature": (torch.Size([4, 3]), torch.float32),
    }


def test_swissroll_hole_no_example() -> None:
    assert SwissRoll(hole=True).sample(0, rng=1)["target"].shape[0] == 0


def test_swissroll_hole_same_seed() -> None:
    model = SwissRoll(hole=True)
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_swissroll_hole_different_seeds() -> None:
    model = SwissRoll(hole=True)
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_swissroll_hole_config_round_trip() -> None:
    model = SwissRoll(hole=True)
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_circles_radius() -> None:
    batch = CirclesClassification(factor=0.5).sample(100, rng=1)
    assert torch.allclose(batch["feature"].norm(dim=1), 1.0 - 0.5 * batch["target"])


def test_circles_ratio() -> None:
    target = CirclesClassification(ratio=1.0).sample(100, rng=1)["target"]
    assert target.sum().item() == 0


def test_moons_first_half_circle() -> None:
    feature = MoonsClassification(ratio=1.0).sample(100, rng=1)["feature"]
    assert torch.allclose(feature.norm(dim=1), torch.ones(100))


def test_moons_second_half_circle() -> None:
    feature = MoonsClassification(ratio=0.0).sample(100, rng=1)["feature"]
    assert torch.allclose((feature - torch.tensor([1.0, 0.5])).norm(dim=1), torch.ones(100))


def test_spirals_opposite_classes() -> None:
    first = SpiralsClassification(ratio=1.0).sample(10, rng=1)["feature"]
    second = SpiralsClassification(ratio=0.0).sample(10, rng=1)["feature"]
    assert torch.allclose(first, -second)


def test_scurve_features() -> None:
    batch = SCurve().sample(100, rng=1)
    t = batch["target"]
    assert torch.allclose(batch["feature"][:, 2], t.sign() * (t.cos() - 1.0))


def test_swissroll_features() -> None:
    batch = SwissRoll().sample(100, rng=1)
    assert torch.allclose(batch["feature"][:, [0, 2]].norm(dim=1), batch["target"])


def test_swissroll_spin() -> None:
    target = SwissRoll(spin=1.0).sample(100, rng=1)["target"]
    assert bool(((target >= math.pi) & (target <= 3 * math.pi)).all())


def test_swissroll_noise() -> None:
    model = SwissRoll(noise_std=1.0)
    batch = model.sample(1000, rng=1)
    radius = batch["feature"][:, [0, 2]].norm(dim=1)
    assert (radius - batch["target"]).std().item() == pytest.approx(1.0, abs=0.1)


def test_circles_incorrect_factor() -> None:
    with pytest.raises(ValueError, match=r"factor"):
        CirclesClassification(factor=1.0)


def test_circles_incorrect_ratio() -> None:
    with pytest.raises(ValueError, match=r"ratio"):
        CirclesClassification(ratio=1.5)


def test_moons_incorrect_noise() -> None:
    with pytest.raises(ValueError, match=r"noise_std"):
        MoonsClassification(noise_std=-1.0)


def test_spirals_incorrect_turns() -> None:
    with pytest.raises(ValueError, match=r"num_turns"):
        SpiralsClassification(num_turns=0.0)


def test_scurve_incorrect_noise() -> None:
    with pytest.raises(ValueError, match=r"noise_std"):
        SCurve(noise_std=-1.0)


def test_swissroll_incorrect_hole() -> None:
    with pytest.raises(TypeError, match=r"hole"):
        SwissRoll(hole=1)


def test_swissroll_incorrect_spin() -> None:
    with pytest.raises(ValueError, match=r"spin"):
        SwissRoll(spin=0.0)


def test_swissroll_spin_with_hole() -> None:
    with pytest.raises(ValueError, match=r"hole"):
        SwissRoll(spin=1.0, hole=True)


#################################
#     Tests for _make_point     #
#################################


@pytest.mark.parametrize(
    ("dataset", "target", "position", "point"),
    [
        (CirclesClassification(), 1.0, 0.25, [0.0, 0.8]),
        (MoonsClassification(), 1.0, 0.5, [1.0, -0.5]),
        (SpiralsClassification(), 0.0, 0.5, [0.0, -0.5]),
    ],
)
def test_make_point(dataset: DatasetModel, target: float, position: float, point: list) -> None:
    coordinates = dataset._make_point(Constant(target), Constant(position))
    values = torch.cat([value.sample(1, rng=1) for value in coordinates])
    assert objects_are_allclose(values, torch.tensor(point), atol=1e-6)
