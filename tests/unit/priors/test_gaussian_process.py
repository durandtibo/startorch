from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.laws.kernels import RBF, Matern, Periodic
from startorch.priors import GaussianProcessPrior

##########################################
#     Tests for GaussianProcessPrior     #
##########################################


def test_gaussian_process_prior_repr() -> None:
    assert str(GaussianProcessPrior()).startswith("GaussianProcessPrior(")


def test_gaussian_process_prior_sample() -> None:
    task = GaussianProcessPrior().sample(seed=1)
    assert task.sample(3, sizes={"time": 8}, rng=1)["value"].shape == (3, 8)


def test_gaussian_process_prior_same_seed() -> None:
    prior = GaussianProcessPrior()
    first = prior.sample(seed=1).sample(2, sizes={"time": 5}, rng=1)
    assert objects_are_equal(first, prior.sample(seed=1).sample(2, sizes={"time": 5}, rng=1))


def test_gaussian_process_prior_seeds_differ() -> None:
    prior = GaussianProcessPrior()
    assert str(prior.sample(seed=1)) != str(prior.sample(seed=2))


def test_gaussian_process_prior_one_term() -> None:
    task = str(GaussianProcessPrior(max_terms=1).sample(seed=1))
    assert "Kernel(" not in task


@pytest.mark.parametrize("name", ["SumKernel(", "ProductKernel("])
def test_gaussian_process_prior_combines_kernels(name: str) -> None:
    prior = GaussianProcessPrior()
    assert name in "".join(str(prior.sample(seed=seed)) for seed in range(20))


def test_draw_kernel() -> None:
    prior = GaussianProcessPrior()
    generator = torch.Generator().manual_seed(0)
    kinds = {type(prior._draw_kernel(generator)) for _ in range(30)}
    assert kinds == {RBF, Matern, Periodic}


@pytest.mark.parametrize("name", ["length_scale", "period", "variance", "noise_std"])
def test_gaussian_process_prior_bound_not_positive(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        GaussianProcessPrior(**{name: (0.0, 1.0)})


def test_gaussian_process_prior_incorrect_max_terms() -> None:
    with pytest.raises(ValueError, match=r"max_terms"):
        GaussianProcessPrior(max_terms=0)
