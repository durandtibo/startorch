from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import constants as ct
from startorch.example import SparseUncorrelated, make_sparse_uncorrelated_regression
from startorch.utils.seed import get_torch_generator

SIZES = [1, 2, 4]


#########################################################
#     Tests for make_sparse_uncorrelated_regression     #
#########################################################


@pytest.mark.parametrize("num_examples", [0, -1])
def test_make_sparse_uncorrelated_regression_incorrect_num_examples(num_examples: int) -> None:
    with pytest.raises(
        RuntimeError,
        match=r"Incorrect value for num_examples. Expected a value greater or equal to 1",
    ):
        make_sparse_uncorrelated_regression(num_examples=num_examples)


@pytest.mark.parametrize("feature_size", [3, 1, 0, -1])
def test_make_sparse_uncorrelated_regression_incorrect_feature_size(feature_size: int) -> None:
    with pytest.raises(
        RuntimeError,
        match=r"Incorrect value for feature_size. Expected a value greater or equal to 4",
    ):
        make_sparse_uncorrelated_regression(feature_size=feature_size)


@pytest.mark.parametrize("noise_std", [-1, -4.2])
def test_make_sparse_uncorrelated_regression_incorrect_noise_std(noise_std: float) -> None:
    with pytest.raises(
        RuntimeError,
        match=r"Incorrect value for noise_std. Expected a value greater or equal to 0",
    ):
        make_sparse_uncorrelated_regression(noise_std=noise_std)


def test_make_sparse_uncorrelated_regression() -> None:
    data = make_sparse_uncorrelated_regression(num_examples=10)
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (10,)
    assert data[ct.TARGET].dtype == torch.float
    features = data[ct.FEATURE]
    assert isinstance(features, torch.Tensor)
    assert features.shape == (10, 4)
    assert features.dtype == torch.float


def test_make_sparse_uncorrelated_regression_feature_size_8() -> None:
    data = make_sparse_uncorrelated_regression(num_examples=10, feature_size=8)
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (10,)
    assert data[ct.TARGET].dtype == torch.float
    features = data[ct.FEATURE]
    assert isinstance(features, torch.Tensor)
    assert features.shape == (10, 8)
    assert features.dtype == torch.float


@pytest.mark.parametrize("num_examples", SIZES)
def test_make_sparse_uncorrelated_regression_num_examples(num_examples: int) -> None:
    data = make_sparse_uncorrelated_regression(num_examples=num_examples)
    assert len(data) == 2
    assert data[ct.TARGET].shape[0] == num_examples
    assert data[ct.FEATURE].shape[0] == num_examples


@pytest.mark.parametrize("feature_size", [5, 8, 10])
def test_make_sparse_uncorrelated_regression_feature_size(feature_size: int) -> None:
    data = make_sparse_uncorrelated_regression(num_examples=10, feature_size=feature_size)
    assert data[ct.FEATURE].shape[1] == feature_size


def test_make_sparse_uncorrelated_regression_noise_std_zero_is_noise_free() -> None:
    # Regression test: noise_std was validated and never used (the noise std was always 1).
    data = make_sparse_uncorrelated_regression(
        num_examples=100, feature_size=6, noise_std=0.0, rng=get_torch_generator(1)
    )
    x = data[ct.FEATURE]
    expected = x[:, 0] + 2 * x[:, 1] - 2 * x[:, 2] - 1.5 * x[:, 3]
    assert objects_are_equal(data[ct.TARGET], expected)


@pytest.mark.parametrize(("noise_std", "residual_std"), [(0.1, 0.1), (5.0, 5.0)])
def test_make_sparse_uncorrelated_regression_noise_std_scales_the_noise(
    noise_std: float, residual_std: float
) -> None:
    data = make_sparse_uncorrelated_regression(
        num_examples=10000, feature_size=6, noise_std=noise_std, rng=get_torch_generator(1)
    )
    x = data[ct.FEATURE]
    residual = data[ct.TARGET] - (x[:, 0] + 2 * x[:, 1] - 2 * x[:, 2] - 1.5 * x[:, 3])
    assert residual.std().item() == pytest.approx(residual_std, rel=0.05)


def test_make_sparse_uncorrelated_regression_noise_std_does_not_change_features() -> None:
    noise_free = make_sparse_uncorrelated_regression(
        num_examples=10, noise_std=0.0, rng=get_torch_generator(1)
    )
    noisy = make_sparse_uncorrelated_regression(
        num_examples=10, noise_std=1.0, rng=get_torch_generator(1)
    )
    assert objects_are_equal(noise_free[ct.FEATURE], noisy[ct.FEATURE])


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_make_sparse_uncorrelated_regression_same_random_seed(noise_std: float) -> None:
    assert objects_are_equal(
        make_sparse_uncorrelated_regression(
            num_examples=10,
            feature_size=8,
            noise_std=noise_std,
            rng=get_torch_generator(1),
        ),
        make_sparse_uncorrelated_regression(
            num_examples=10,
            feature_size=8,
            noise_std=noise_std,
            rng=get_torch_generator(1),
        ),
    )


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_make_sparse_uncorrelated_regression_different_random_seeds(noise_std: float) -> None:
    assert not objects_are_equal(
        make_sparse_uncorrelated_regression(
            num_examples=10,
            feature_size=8,
            noise_std=noise_std,
            rng=get_torch_generator(1),
        ),
        make_sparse_uncorrelated_regression(
            num_examples=10,
            feature_size=8,
            noise_std=noise_std,
            rng=get_torch_generator(2),
        ),
    )


########################################
#     Tests for SparseUncorrelated     #
########################################


def test_sparse_uncorrelated_generate() -> None:
    generator = SparseUncorrelated(feature_size=5, noise_std=0.5)
    assert objects_are_equal(
        generator.generate((4,), rng=get_torch_generator(1)),
        make_sparse_uncorrelated_regression(
            num_examples=4, feature_size=5, noise_std=0.5, rng=get_torch_generator(1)
        ),
    )


def test_sparse_uncorrelated_incorrect_noise_std() -> None:
    with pytest.raises(RuntimeError, match=r"Incorrect value for noise_std"):
        SparseUncorrelated(noise_std=-1.0)
