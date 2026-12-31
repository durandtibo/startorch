from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch import constants as ct
from startorch.example.tabular import SparseUncorrelated

SIZES = [1, 2, 4]


@pytest.mark.parametrize("feature_size", [3, 1, 0, -1])
def test_sparse_uncorrelated_regression_incorrect_feature_size(feature_size: int) -> None:
    with pytest.raises(
        ValueError,
        match=r"feature_size must be greater than or equal to 4",
    ):
        SparseUncorrelated(feature_size=feature_size).generate((100,))


@pytest.mark.parametrize("noise_std", [-1, -4.2])
def test_sparse_uncorrelated_regression_incorrect_noise_std(noise_std: float) -> None:
    with pytest.raises(
        ValueError,
        match=r"noise_std must be greater than or equal to 0",
    ):
        SparseUncorrelated(noise_std=noise_std).generate((100,))


def test_sparse_uncorrelated_regression() -> None:
    data = SparseUncorrelated().generate((10,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (10,)
    assert data[ct.TARGET].dtype == torch.float
    features = data[ct.FEATURE]
    assert isinstance(features, torch.Tensor)
    assert features.shape == (10, 4)
    assert features.dtype == torch.float


def test_sparse_uncorrelated_regression_feature_size_8() -> None:
    data = SparseUncorrelated(feature_size=8).generate((10,))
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
def test_sparse_uncorrelated_regression_num_examples(num_examples: int) -> None:
    data = SparseUncorrelated().generate((num_examples,))
    assert len(data) == 2
    assert data[ct.TARGET].shape[0] == num_examples
    assert data[ct.FEATURE].shape[0] == num_examples


@pytest.mark.parametrize("feature_size", [5, 8, 10])
def test_sparse_uncorrelated_regression_feature_size(feature_size: int) -> None:
    data = SparseUncorrelated(feature_size=feature_size).generate((10,))
    assert data[ct.FEATURE].shape[1] == feature_size


def test_sparse_uncorrelated_regression_noise_std_zero_is_noise_free() -> None:
    # Regression test: noise_std was validated and never used (the noise std was always 1).
    data = SparseUncorrelated(feature_size=6, noise_std=0.0).generate(
        (100,), rng=make_torch_generator(1)
    )
    x = data[ct.FEATURE]
    expected = x[:, 0] + 2 * x[:, 1] - 2 * x[:, 2] - 1.5 * x[:, 3]
    assert objects_are_equal(data[ct.TARGET], expected)


@pytest.mark.parametrize(("noise_std", "residual_std"), [(0.1, 0.1), (5.0, 5.0)])
def test_sparse_uncorrelated_regression_noise_std_scales_the_noise(
    noise_std: float, residual_std: float
) -> None:
    data = SparseUncorrelated(feature_size=6, noise_std=noise_std).generate(
        (10000,), rng=make_torch_generator(1)
    )
    x = data[ct.FEATURE]
    residual = data[ct.TARGET] - (x[:, 0] + 2 * x[:, 1] - 2 * x[:, 2] - 1.5 * x[:, 3])
    assert residual.std().item() == pytest.approx(residual_std, rel=0.05)


def test_sparse_uncorrelated_regression_noise_std_does_not_change_features() -> None:
    noise_free = SparseUncorrelated(noise_std=0.0).generate((10,), rng=make_torch_generator(1))
    noisy = SparseUncorrelated(noise_std=1.0).generate((10,), rng=make_torch_generator(1))
    assert objects_are_equal(noise_free[ct.FEATURE], noisy[ct.FEATURE])


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_sparse_uncorrelated_regression_same_random_seed(noise_std: float) -> None:
    assert objects_are_equal(
        SparseUncorrelated(feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(1)
        ),
        SparseUncorrelated(feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(1)
        ),
    )


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_sparse_uncorrelated_regression_different_random_seeds(noise_std: float) -> None:
    assert not objects_are_equal(
        SparseUncorrelated(feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(1)
        ),
        SparseUncorrelated(feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(2)
        ),
    )


########################################
#     Tests for SparseUncorrelated     #
########################################


def test_sparse_uncorrelated_generate() -> None:
    generator = SparseUncorrelated(feature_size=5, noise_std=0.5)
    assert objects_are_equal(
        generator.generate((4,), rng=make_torch_generator(1)),
        SparseUncorrelated(feature_size=5, noise_std=0.5).generate(
            (4,), rng=make_torch_generator(1)
        ),
    )


def test_sparse_uncorrelated_incorrect_noise_std() -> None:
    with pytest.raises(ValueError, match=r"noise_std must be greater than or equal to 0"):
        SparseUncorrelated(noise_std=-1.0)


@pytest.mark.parametrize("size", [(0,), (2, 0), (4,), (2, 3)])
def test_sparse_uncorrelated_generate_size(size: tuple[int, ...]) -> None:
    data = SparseUncorrelated(noise_std=0.1).generate(size)
    assert all(value.shape[: len(size)] == size for value in data.values())
