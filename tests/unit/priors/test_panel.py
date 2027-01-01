from __future__ import annotations

import pytest
from coola.equality import objects_are_allclose

from startorch.priors import HierarchicalPanelPrior

############################################
#     Tests for HierarchicalPanelPrior     #
############################################


def test_hierarchical_panel_prior_repr() -> None:
    assert str(HierarchicalPanelPrior()).startswith("HierarchicalPanelPrior(")


def test_hierarchical_panel_prior_sample() -> None:
    task = HierarchicalPanelPrior(num_series=(3, 3)).sample(seed=1)
    assert task.sample(2, sizes={"time": 5}, rng=1)["value"].shape == (2, 5, 3)


def test_hierarchical_panel_prior_linear_series() -> None:
    task = HierarchicalPanelPrior(noise_std=(1e-9, 1e-9)).sample(seed=1)
    batch = task.sample(2, sizes={"time": 5}, rng=1, keep="all")
    assert objects_are_allclose(
        batch["value"][:, 4], batch["level"] + 4 * batch["slope"], atol=1e-5
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("num_series", (0, 1)),
        ("level_spread", (0.0, 1.0)),
        ("slope_std", 0.0),
        ("noise_std", (0.0, 1.0)),
    ],
)
def test_hierarchical_panel_prior_incorrect_value(name: str, value: object) -> None:
    with pytest.raises(ValueError, match=name):
        HierarchicalPanelPrior(**{name: value})


def test_hierarchical_panel_prior_bound_not_an_integer() -> None:
    with pytest.raises(TypeError, match=r"num_series"):
        HierarchicalPanelPrior(num_series=(1.5, 2))
