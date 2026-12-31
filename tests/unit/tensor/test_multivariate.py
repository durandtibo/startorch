from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.core import Full, Stream
from startorch.tensor import Dirichlet, LowRank, MultivariateNormal, Uniform
from startorch.tensor.multivariate import _resolve_mean, _sample_mean

########################################
#     Tests for MultivariateNormal     #
########################################


def test_multivariate_normal_repr() -> None:
    assert repr(MultivariateNormal()) == "MultivariateNormal(mean=0.0, covariance=None)"


@pytest.mark.parametrize("size", [(3,), (4, 3), (2, 5, 3), (0, 3), (4, 0)])
def test_multivariate_normal_generate_shape(size: tuple[int, ...]) -> None:
    assert MultivariateNormal().generate(size).shape == size


def test_multivariate_normal_generate_default_is_standard_normal() -> None:
    values = MultivariateNormal().generate((4, 3), rng=make_torch_generator(1))
    expected = torch.randn(
        4, 3, generator=Stream.from_rng(make_torch_generator(1)).child("values").torch("cpu")
    )
    assert objects_are_equal(values, expected)


def test_multivariate_normal_generate_mean_and_covariance() -> None:
    generator = MultivariateNormal([1.0, 2.0], [[4.0, 0.0], [0.0, 9.0]])
    noise = torch.randn(
        5, 2, generator=Stream.from_rng(make_torch_generator(1)).child("values").torch("cpu")
    )
    assert generator.generate((5, 2), rng=make_torch_generator(1)).allclose(
        noise * torch.tensor([2.0, 3.0]) + torch.tensor([1.0, 2.0])
    )


def test_multivariate_normal_generate_parameter_generators() -> None:
    generator = MultivariateNormal(Uniform(), Full(1.0))
    assert generator.generate((4, 1)).shape == (4, 1)


def test_multivariate_normal_does_not_share_data() -> None:
    mean = torch.zeros(2)
    generator = MultivariateNormal(mean)
    mean.add_(100)
    assert torch.all(generator.generate((10, 2), rng=make_torch_generator(1)).abs() < 10)


def test_multivariate_normal_missing_dimension() -> None:
    with pytest.raises(ValueError, match=r"at least 1 dimension"):
        MultivariateNormal().generate(())


@pytest.mark.parametrize("mean", [[[0.0]], [math.nan], math.inf])
def test_multivariate_normal_incorrect_mean(mean: object) -> None:
    with pytest.raises(ValueError, match=r"`mean`"):
        MultivariateNormal(mean)


def test_multivariate_normal_incorrect_covariance() -> None:
    with pytest.raises(ValueError, match=r"`covariance` has to be positive definite"):
        MultivariateNormal(covariance=[[1.0, 2.0], [2.0, 1.0]])


def test_multivariate_normal_incompatible_data() -> None:
    with pytest.raises(ValueError, match=r"have different sizes"):
        MultivariateNormal([0.0], [[1.0, 0.0], [0.0, 1.0]])


def test_multivariate_normal_mean_does_not_match_size() -> None:
    with pytest.raises(ValueError, match=r"`mean` has 2 values"):
        MultivariateNormal([0.0, 0.0]).generate((4, 3))


def test_multivariate_normal_covariance_does_not_match_size() -> None:
    generator = MultivariateNormal(covariance=[[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match=r"has to be the size of `covariance`"):
        generator.generate((4, 3))


def test_multivariate_normal_incorrect_generated_covariance() -> None:
    generator = MultivariateNormal(covariance=1.0)
    with pytest.raises(ValueError, match=r"positive definite"):
        generator.generate((4, 2))


###################################
#     Tests for _resolve_mean     #
###################################


def test_resolve_mean_data() -> None:
    assert objects_are_equal(_resolve_mean([1, 2]), torch.tensor([1.0, 2.0]))


def test_resolve_mean_number() -> None:
    assert repr(_resolve_mean(1.0)) == "Full(value=1.0, dtype=None)"


def test_resolve_mean_not_a_vector() -> None:
    with pytest.raises(ValueError, match=r"`mean` has to be a 1D tensor"):
        _resolve_mean(torch.ones(2, 2))


##################################
#     Tests for _sample_mean     #
##################################


def test_sample_mean_data() -> None:
    assert objects_are_equal(
        _sample_mean(torch.ones(3), 3, Stream(1), torch.device("cpu")), torch.ones(3)
    )


def test_sample_mean_generator() -> None:
    assert objects_are_equal(
        _sample_mean(Full(2.0), 3, Stream(1), torch.device("cpu")), torch.full((3,), 2.0)
    )


def test_sample_mean_incorrect_size() -> None:
    with pytest.raises(ValueError, match=r"`mean` has 2 values"):
        _sample_mean(torch.ones(2), 3, Stream(1), torch.device("cpu"))


###############################
#     Tests for Dirichlet     #
###############################


def test_dirichlet_repr() -> None:
    assert repr(Dirichlet()) == "Dirichlet(concentration=1.0)"


@pytest.mark.parametrize("size", [(3,), (4, 3), (2, 5, 3), (0, 3), (4, 0)])
def test_dirichlet_generate_shape(size: tuple[int, ...]) -> None:
    assert Dirichlet().generate(size).shape == size


def test_dirichlet_generate_values_sum_to_1() -> None:
    values = Dirichlet([1.0, 2.0, 3.0]).generate((100, 3), rng=make_torch_generator(1))
    assert values.sum(dim=-1).allclose(torch.ones(100))


def test_dirichlet_generate_values_non_negative() -> None:
    values = Dirichlet(0.1).generate((100, 3), rng=make_torch_generator(1))
    assert torch.all(values >= 0)


def test_dirichlet_generate_generator() -> None:
    values = Dirichlet(Uniform(1.0, 2.0)).generate((4, 3), rng=make_torch_generator(1))
    assert values.sum(dim=-1).allclose(torch.ones(4))


def test_dirichlet_missing_dimension() -> None:
    with pytest.raises(ValueError, match=r"at least 1 dimension"):
        Dirichlet().generate(())


@pytest.mark.parametrize("concentration", [[0.0], [-1.0], [math.nan], [[1.0]], 0.0])
def test_dirichlet_incorrect_concentration(concentration: object) -> None:
    with pytest.raises(ValueError, match=r"`concentration`"):
        Dirichlet(concentration)


def test_dirichlet_concentration_does_not_match_size() -> None:
    with pytest.raises(ValueError, match=r"`concentration` has 2 values"):
        Dirichlet([1.0, 1.0]).generate((4, 3))


def test_dirichlet_incorrect_generated_concentration() -> None:
    with pytest.raises(ValueError, match=r"`concentration` values have to be greater than 0"):
        Dirichlet(Uniform(-2.0, -1.0)).generate((4, 3))


#############################
#     Tests for LowRank     #
#############################


def test_low_rank_repr() -> None:
    assert repr(LowRank(1.0, rank=2)) == "LowRank(factor=1.0, mean=0.0, noise_std=0.0, rank=2)"


def test_low_rank_repr_of_data_has_its_rank() -> None:
    assert "(rank): 1" in repr(LowRank([[1.0], [2.0]]))


@pytest.mark.parametrize("size", [(3,), (4, 3), (2, 5, 3), (0, 3), (4, 0)])
def test_low_rank_generate_shape(size: tuple[int, ...]) -> None:
    assert LowRank(Uniform(), rank=2).generate(size).shape == size


def test_low_rank_generate_rank() -> None:
    values = LowRank(Uniform(), rank=2).generate((100, 5), rng=make_torch_generator(1))
    assert torch.linalg.matrix_rank(values, atol=1e-4).item() == 2


def test_low_rank_generate_noise_fills_the_space() -> None:
    values = LowRank(Uniform(), rank=2, noise_std=0.5).generate(
        (100, 5), rng=make_torch_generator(1)
    )
    assert torch.linalg.matrix_rank(values, atol=1e-4).item() == 5


def test_low_rank_generate_data_and_mean() -> None:
    generator = LowRank([[1.0], [2.0]], mean=[10.0, 20.0])
    latent = torch.randn(
        4, 1, generator=Stream.from_rng(make_torch_generator(1)).child("values").torch("cpu")
    )
    values = generator.generate((4, 2), rng=make_torch_generator(1))
    assert values.allclose(latent * torch.tensor([1.0, 2.0]) + torch.tensor([10.0, 20.0]))


def test_low_rank_missing_rank() -> None:
    with pytest.raises(ValueError, match=r"`rank` is required"):
        LowRank(Uniform())


def test_low_rank_incorrect_rank() -> None:
    with pytest.raises(ValueError, match=r"rank"):
        LowRank(Uniform(), rank=0)


def test_low_rank_incorrect_rank_type() -> None:
    with pytest.raises(TypeError, match=r"rank must be"):
        LowRank(Uniform(), rank=1.5)


def test_low_rank_rank_contradicts_factor() -> None:
    with pytest.raises(ValueError, match=r"does not have `rank`=2 columns"):
        LowRank([[1.0], [2.0]], rank=2)


@pytest.mark.parametrize("factor", [[1.0, 2.0], [[math.nan]], math.nan])
def test_low_rank_incorrect_factor(factor: object) -> None:
    with pytest.raises(ValueError, match=r"`factor`"):
        LowRank(factor, rank=1)


def test_low_rank_incorrect_noise_std() -> None:
    with pytest.raises(ValueError, match=r"noise_std"):
        LowRank([[1.0]], noise_std=-1.0)


def test_low_rank_factor_does_not_match_size() -> None:
    with pytest.raises(ValueError, match=r"`factor` has 2 rows"):
        LowRank([[1.0], [2.0]]).generate((4, 3))


def test_low_rank_mean_does_not_match_size() -> None:
    with pytest.raises(ValueError, match=r"`mean` has 3 values"):
        LowRank([[1.0], [2.0]], mean=[0.0, 0.0, 0.0]).generate((4, 2))
