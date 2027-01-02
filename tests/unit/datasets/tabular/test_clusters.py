from __future__ import annotations

import pytest
from coola.equality import objects_are_allclose

from startorch.datasets.tabular import dirichlet_process_mixture

###############################################
#     Tests for dirichlet_process_mixture     #
###############################################


def test_dirichlet_process_mixture_features_near_centers() -> None:
    model = dirichlet_process_mixture(noise_std=1e-6)
    batch = model.sample(32, rng=1, keep="all")
    assert objects_are_allclose(batch["input"], batch["centers"][batch["target"]], atol=1e-4)


def test_dirichlet_process_mixture_concentration_gives_more_clusters() -> None:
    few = dirichlet_process_mixture(concentration=0.1).sample(500, rng=1)["target"]
    many = dirichlet_process_mixture(concentration=10.0).sample(500, rng=1)["target"]
    assert few.unique().numel() < many.unique().numel()


@pytest.mark.parametrize("name", ["feature_size", "center_std", "noise_std", "max_clusters"])
def test_dirichlet_process_mixture_incorrect(name: str) -> None:
    with pytest.raises(ValueError, match=r"feature_size|center_std|noise_std|num_sticks"):
        dirichlet_process_mixture(**{name: -1})
