from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.datasets.tabular import Hierarchical

##################################
#     Tests for Hierarchical     #
##################################


def test_hierarchical_intercepts_only() -> None:
    dataset = Hierarchical(num_groups=3, slope_std=0.0, intercept_std=2.0, noise_std=0.0, seed=1)
    batch = dataset.sample(200, rng=1)
    # without noise, the residual of the shared weights only depends on the group
    feature, target = batch["feature"], batch["target"]
    design = torch.cat([feature, torch.nn.functional.one_hot(batch["group"], 3).float()], dim=1)
    solution = torch.linalg.lstsq(design, target.unsqueeze(1)).solution
    assert objects_are_allclose(design @ solution, target.unsqueeze(1), atol=1e-4)


def test_hierarchical_slopes_differ_between_groups() -> None:
    dataset = Hierarchical(num_groups=2, feature_size=1, intercept_std=0.0, noise_std=0.0, seed=1)
    batch = dataset.sample(100, rng=1)
    ratio = batch["target"] / batch["feature"][:, 0]
    assert abs(ratio[batch["group"] == 0][0] - ratio[batch["group"] == 1][0]) > 0.05


def test_hierarchical_groups() -> None:
    batch = Hierarchical(num_groups=4, seed=1).sample(1000, rng=1)
    assert batch["group"].unique().tolist() == [0, 1, 2, 3]


def test_hierarchical_log_prob() -> None:
    dataset = Hierarchical(seed=1)
    assert torch.isfinite(dataset.log_prob(dataset.sample(8, rng=1))).all()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("num_groups", 0),
        ("feature_size", 0),
        ("intercept_std", -1.0),
        ("slope_std", -1.0),
        ("noise_std", -1.0),
    ],
)
def test_hierarchical_incorrect_argument(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        Hierarchical(seed=1, **{name: value})
