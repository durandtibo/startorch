from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch import constants as ct
from startorch.example.tabular import Friedman1Regression, Friedman2Regression, Friedman3Regression
from startorch.example.tabular.friedman import _make_features

SIZES = [1, 2, 4]


#########################################
#     Tests for Friedman1Regression     #
#########################################


def test_friedman1_regression_str() -> None:
    assert str(Friedman1Regression()).startswith("Friedman1Regression(")


@pytest.mark.parametrize("feature_size", [4, 1, 0, -1])
def test_friedman1_regression_incorrect_feature_size(feature_size: int) -> None:
    with pytest.raises(
        ValueError,
        match=r"feature_size must be greater than or equal to 5",
    ):
        Friedman1Regression(feature_size=feature_size)


@pytest.mark.parametrize("noise_std", [-1, -4.2])
def test_friedman1_regression_incorrect_noise_std(noise_std: float) -> None:
    with pytest.raises(
        ValueError,
        match=r"noise_std must be greater than or equal to 0",
    ):
        Friedman1Regression(noise_std=noise_std)


@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("feature_size", [5, 8, 10])
def test_friedman1_regression_generate(batch_size: int, feature_size: int) -> None:
    data = Friedman1Regression(feature_size=feature_size).generate((batch_size,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (batch_size,)
    assert data[ct.TARGET].dtype == torch.float
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert data[ct.FEATURE].shape == (batch_size, feature_size)
    assert data[ct.FEATURE].dtype == torch.float


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_friedman1_regression_generate_same_random_seed(noise_std: float) -> None:
    generator = Friedman1Regression(feature_size=8, noise_std=noise_std)
    assert objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_friedman1_regression_generate_different_random_seeds(noise_std: float) -> None:
    generator = Friedman1Regression(feature_size=8, noise_std=noise_std)
    assert not objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(2)),
    )


def test_friedman1_regression_generate_targets_without_noise() -> None:
    data = Friedman1Regression(feature_size=7).generate((64,), rng=make_torch_generator(1))
    x = data[ct.FEATURE]
    expected = (
        10 * torch.sin(math.pi * x[:, 0] * x[:, 1])
        + 20 * (x[:, 2] - 0.5) ** 2
        + 10 * x[:, 3]
        + 5 * x[:, 4]
    )
    assert data[ct.TARGET].allclose(expected)


#########################################
#     Tests for Friedman2Regression     #
#########################################


def test_friedman2_regression_str() -> None:
    assert str(Friedman2Regression()).startswith("Friedman2Regression(")


@pytest.mark.parametrize("feature_size", [3, 1, 0, -1])
def test_friedman2_regression_incorrect_feature_size(feature_size: int) -> None:
    with pytest.raises(
        ValueError,
        match=r"feature_size must be greater than or equal to 4",
    ):
        Friedman2Regression(feature_size=feature_size)


@pytest.mark.parametrize("noise_std", [-1, -4.2])
def test_friedman2_regression_incorrect_noise_std(noise_std: float) -> None:
    with pytest.raises(
        ValueError,
        match=r"noise_std must be greater than or equal to 0",
    ):
        Friedman2Regression(noise_std=noise_std)


@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("feature_size", [5, 8, 10])
def test_friedman2_regression_generate(batch_size: int, feature_size: int) -> None:
    data = Friedman2Regression(feature_size=feature_size).generate((batch_size,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (batch_size,)
    assert data[ct.TARGET].dtype == torch.float
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert data[ct.FEATURE].shape == (batch_size, feature_size)
    assert data[ct.FEATURE].dtype == torch.float


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_friedman2_regression_generate_same_random_seed(noise_std: float) -> None:
    generator = Friedman2Regression(feature_size=8, noise_std=noise_std)
    assert objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_friedman2_regression_generate_different_random_seeds(noise_std: float) -> None:
    generator = Friedman2Regression(feature_size=8, noise_std=noise_std)
    assert not objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(2)),
    )


def test_friedman2_regression_generate_targets_without_noise() -> None:
    data = Friedman2Regression(feature_size=6).generate((64,), rng=make_torch_generator(1))
    x = data[ct.FEATURE]
    expected = torch.hypot(x[:, 0], x[:, 1] * x[:, 2] - 1 / (x[:, 1] * x[:, 3]))
    assert data[ct.TARGET].allclose(expected)


#########################################
#     Tests for Friedman3Regression     #
#########################################


def test_friedman3_regression_str() -> None:
    assert str(Friedman3Regression()).startswith("Friedman3Regression(")


@pytest.mark.parametrize("feature_size", [3, 1, 0, -1])
def test_friedman3_regression_incorrect_feature_size(feature_size: int) -> None:
    with pytest.raises(
        ValueError,
        match=r"feature_size must be greater than or equal to 4",
    ):
        Friedman3Regression(feature_size=feature_size)


@pytest.mark.parametrize("noise_std", [-1, -4.2])
def test_friedman3_regression_incorrect_noise_std(noise_std: float) -> None:
    with pytest.raises(
        ValueError,
        match=r"noise_std must be greater than or equal to 0",
    ):
        Friedman3Regression(noise_std=noise_std)


@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("feature_size", [5, 8, 10])
def test_friedman3_regression_generate(batch_size: int, feature_size: int) -> None:
    data = Friedman3Regression(feature_size=feature_size).generate((batch_size,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (batch_size,)
    assert data[ct.TARGET].dtype == torch.float
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert data[ct.FEATURE].shape == (batch_size, feature_size)
    assert data[ct.FEATURE].dtype == torch.float


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_friedman3_regression_generate_same_random_seed(noise_std: float) -> None:
    generator = Friedman3Regression(feature_size=8, noise_std=noise_std)
    assert objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_friedman3_regression_generate_different_random_seeds(noise_std: float) -> None:
    generator = Friedman3Regression(feature_size=8, noise_std=noise_std)
    assert not objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(2)),
    )


def test_friedman1_regression() -> None:
    data = Friedman1Regression(feature_size=8).generate((10,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (10,)
    assert data[ct.TARGET].dtype == torch.float
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert data[ct.FEATURE].shape == (10, 8)
    assert data[ct.FEATURE].dtype == torch.float


@pytest.mark.parametrize("num_examples", SIZES)
def test_friedman1_regression_num_examples(num_examples: int) -> None:
    data = Friedman1Regression().generate((num_examples,))
    assert len(data) == 2
    assert data[ct.TARGET].shape[0] == num_examples
    assert data[ct.FEATURE].shape[0] == num_examples


@pytest.mark.parametrize("feature_size", [5, 8, 10])
def test_friedman1_regression_feature_size(feature_size: int) -> None:
    data = Friedman1Regression(feature_size=feature_size).generate((10,))
    assert data[ct.FEATURE].shape[1] == feature_size


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_friedman1_regression_same_random_seed(noise_std: float) -> None:
    assert objects_are_equal(
        Friedman1Regression(feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(1)
        ),
        Friedman1Regression(feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(1)
        ),
    )


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_friedman1_regression_different_random_seeds(noise_std: float) -> None:
    assert not objects_are_equal(
        Friedman1Regression(feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(1)
        ),
        Friedman1Regression(feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(2)
        ),
    )


def test_friedman2_regression() -> None:
    data = Friedman2Regression().generate((10,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (10,)
    assert data[ct.TARGET].dtype == torch.float
    features = data[ct.FEATURE]
    assert isinstance(features, torch.Tensor)
    assert features.shape == (10, 4)
    assert features.dtype == torch.float

    assert torch.all(features[:, 0] >= 0.0)
    assert torch.all(features[:, 0] <= 100.0)
    assert torch.all(40.0 * math.pi <= features[:, 1])
    assert torch.all(features[:, 1] <= 560.0 * math.pi)
    assert torch.all(features[:, 2] >= 0.0)
    assert torch.all(features[:, 2] <= 1.0)
    assert torch.all(features[:, 3] >= 1.0)
    assert torch.all(features[:, 3] <= 11.0)


def test_friedman2_regression_feature_size_8() -> None:
    data = Friedman2Regression(feature_size=8).generate((10,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (10,)
    assert data[ct.TARGET].dtype == torch.float
    features = data[ct.FEATURE]
    assert isinstance(features, torch.Tensor)
    assert features.shape == (10, 8)
    assert features.dtype == torch.float

    assert torch.all(features[:, 0] >= 0.0)
    assert torch.all(features[:, 0] <= 100.0)
    assert torch.all(40.0 * math.pi <= features[:, 1])
    assert torch.all(features[:, 1] <= 560.0 * math.pi)
    assert torch.all(features[:, 2] >= 0.0)
    assert torch.all(features[:, 2] <= 1.0)
    assert torch.all(features[:, 3] >= 1.0)
    assert torch.all(features[:, 3] <= 11.0)
    assert torch.all(features[:, 4:] >= 0.0)
    assert torch.all(features[:, 4:] <= 1)


@pytest.mark.parametrize("num_examples", SIZES)
def test_friedman2_regression_num_examples(num_examples: int) -> None:
    data = Friedman2Regression().generate((num_examples,))
    assert len(data) == 2
    assert data[ct.TARGET].shape[0] == num_examples
    assert data[ct.FEATURE].shape[0] == num_examples


@pytest.mark.parametrize("feature_size", [5, 8, 10])
def test_friedman2_regression_feature_size(feature_size: int) -> None:
    data = Friedman2Regression(feature_size=feature_size).generate((10,))
    assert data[ct.FEATURE].shape[1] == feature_size


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_friedman2_regression_same_random_seed(noise_std: float) -> None:
    assert objects_are_equal(
        Friedman2Regression(feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(1)
        ),
        Friedman2Regression(feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(1)
        ),
    )


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_friedman2_regression_different_random_seeds(noise_std: float) -> None:
    assert not objects_are_equal(
        Friedman2Regression(feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(1)
        ),
        Friedman2Regression(feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(2)
        ),
    )


def test_friedman3_regression() -> None:
    data = Friedman3Regression().generate((10,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (10,)
    assert data[ct.TARGET].dtype == torch.float
    features = data[ct.FEATURE]
    assert isinstance(features, torch.Tensor)
    assert features.shape == (10, 4)
    assert features.dtype == torch.float

    assert torch.all(features[:, 0] >= 0.0)
    assert torch.all(features[:, 0] <= 100.0)
    assert torch.all(40.0 * math.pi <= features[:, 1])
    assert torch.all(features[:, 1] <= 560.0 * math.pi)
    assert torch.all(features[:, 2] >= 0.0)
    assert torch.all(features[:, 2] <= 1.0)
    assert torch.all(features[:, 3] >= 1.0)
    assert torch.all(features[:, 3] <= 11.0)


def test_friedman3_regression_feature_size_8() -> None:
    data = Friedman3Regression(feature_size=8).generate((10,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (10,)
    assert data[ct.TARGET].dtype == torch.float
    features = data[ct.FEATURE]
    assert isinstance(features, torch.Tensor)
    assert features.shape == (10, 8)
    assert features.dtype == torch.float

    assert torch.all(features[:, 0] >= 0.0)
    assert torch.all(features[:, 0] <= 100.0)
    assert torch.all(40.0 * math.pi <= features[:, 1])
    assert torch.all(features[:, 1] <= 560.0 * math.pi)
    assert torch.all(features[:, 2] >= 0.0)
    assert torch.all(features[:, 2] <= 1.0)
    assert torch.all(features[:, 3] >= 1.0)
    assert torch.all(features[:, 3] <= 11.0)
    assert torch.all(features[:, 4:] >= 0.0)
    assert torch.all(features[:, 4:] <= 1)


@pytest.mark.parametrize("num_examples", SIZES)
def test_friedman3_regression_num_examples(num_examples: int) -> None:
    data = Friedman3Regression().generate((num_examples,))
    assert len(data) == 2
    assert data[ct.TARGET].shape[0] == num_examples
    assert data[ct.FEATURE].shape[0] == num_examples


@pytest.mark.parametrize("feature_size", [5, 8, 10])
def test_friedman3_regression_feature_size(feature_size: int) -> None:
    data = Friedman3Regression(feature_size=feature_size).generate((10,))
    assert data[ct.FEATURE].shape[1] == feature_size


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_friedman3_regression_same_random_seed(noise_std: float) -> None:
    assert objects_are_equal(
        Friedman3Regression(feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(1)
        ),
        Friedman3Regression(feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(1)
        ),
    )


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_friedman3_regression_different_random_seeds(noise_std: float) -> None:
    assert not objects_are_equal(
        Friedman3Regression(feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(1)
        ),
        Friedman3Regression(feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(2)
        ),
    )


@pytest.mark.parametrize("size", [(0,), (2, 0), (4,), (2, 3)])
def test_friedman1_regression_generate_size(size: tuple[int, ...]) -> None:
    data = Friedman1Regression(noise_std=0.1).generate(size)
    assert all(value.shape[: len(size)] == size for value in data.values())


@pytest.mark.parametrize("size", [(0,), (2, 0), (4,), (2, 3)])
def test_friedman2_regression_generate_size(size: tuple[int, ...]) -> None:
    data = Friedman2Regression(noise_std=0.1).generate(size)
    assert all(value.shape[: len(size)] == size for value in data.values())


@pytest.mark.parametrize("size", [(0,), (2, 0), (4,), (2, 3)])
def test_friedman3_regression_generate_size(size: tuple[int, ...]) -> None:
    data = Friedman3Regression(noise_std=0.1).generate(size)
    assert all(value.shape[: len(size)] == size for value in data.values())


def test_friedman3_regression_generate_targets_without_noise() -> None:
    data = Friedman3Regression(feature_size=6).generate((64,), rng=make_torch_generator(1))
    x = data[ct.FEATURE]
    expected = torch.atan((x[:, 1] * x[:, 2] - 1 / (x[:, 1] * x[:, 3])) / x[:, 0])
    assert data[ct.TARGET].allclose(expected)


####################################
#     Tests for _make_features     #
####################################


def test_make_features_ranges() -> None:
    features = _make_features(1000, 5, rng=make_torch_generator(1))
    low = torch.tensor([0.0, 40 * math.pi, 0.0, 1.0, 0.0])
    high = torch.tensor([100.0, 560 * math.pi, 1.0, 11.0, 1.0])
    assert bool(((features >= low) & (features < high)).all())


def test_make_features_same_random_seed() -> None:
    assert torch.equal(
        _make_features(4, 4, rng=make_torch_generator(1)),
        _make_features(4, 4, rng=make_torch_generator(1)),
    )


def test_make_features_empty() -> None:
    assert _make_features(0, 4, rng=None).shape == (0, 4)
