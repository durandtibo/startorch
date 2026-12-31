from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch import constants as ct
from startorch.example.tabular import LinearRegression, make_uniform_linear_regression
from startorch.example.tabular.regression import _get_uniform_weights

SIZES = [1, 2, 4]


######################################
#     Tests for LinearRegression     #
######################################


def test_linear_regression_str() -> None:
    assert str(make_uniform_linear_regression(random_seed=1)).startswith("LinearRegression(")


@pytest.mark.parametrize("noise_std", [-1, -4.2])
def test_linear_regression_incorrect_noise_std(noise_std: float) -> None:
    with pytest.raises(
        ValueError,
        match=r"noise_std must be greater than or equal to 0",
    ):
        make_uniform_linear_regression(noise_std=noise_std, random_seed=1)


@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("feature_size", [5, 8, 10])
def test_linear_regression_generate(batch_size: int, feature_size: int) -> None:
    data = make_uniform_linear_regression(feature_size=feature_size, random_seed=1).generate(
        (batch_size,)
    )
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (batch_size,)
    assert data[ct.TARGET].dtype == torch.float
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert data[ct.FEATURE].shape == (batch_size, feature_size)
    assert data[ct.FEATURE].dtype == torch.float


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
@pytest.mark.parametrize("bias", [0.0, 1.0])
def test_linear_regression_generate_same_random_seed(noise_std: float, bias: float) -> None:
    generator = make_uniform_linear_regression(noise_std=noise_std, bias=bias, random_seed=1)
    assert objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
@pytest.mark.parametrize("bias", [0.0, 1.0])
def test_linear_regression_generate_different_random_seeds(noise_std: float, bias: float) -> None:
    generator = make_uniform_linear_regression(noise_std=noise_std, bias=bias, random_seed=1)
    assert not objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(2)),
    )


def test_linear_regression() -> None:
    data = LinearRegression(weights=torch.ones(8)).generate((10,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (10,)
    assert data[ct.TARGET].dtype == torch.float
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert data[ct.FEATURE].shape == (10, 8)
    assert data[ct.FEATURE].dtype == torch.float


def test_linear_regression_incorrect_weights() -> None:
    with pytest.raises(ValueError, match=r"`weights` has to be a 1D tensor"):
        LinearRegression(weights=torch.ones(8, 2))


def test_linear_regression_scalar_weights() -> None:
    with pytest.raises(ValueError, match=r"`weights` has to be a 1D tensor"):
        LinearRegression(weights=1.0)


def test_linear_regression_nan_weights() -> None:
    with pytest.raises(ValueError, match=r"All the `weights` values have to be finite"):
        LinearRegression(weights=[1.0, float("nan")])


@pytest.mark.parametrize("num_examples", SIZES)
def test_linear_regression_num_examples(num_examples: int) -> None:
    data = LinearRegression(weights=torch.ones(10)).generate((num_examples,))
    assert len(data) == 2
    assert data[ct.TARGET].shape[0] == num_examples
    assert data[ct.FEATURE].shape[0] == num_examples


@pytest.mark.parametrize("feature_size", SIZES)
def test_linear_regression_feature_size(feature_size: int) -> None:
    data = LinearRegression(weights=torch.ones(feature_size)).generate((10,))
    assert data[ct.FEATURE].shape == (10, feature_size)


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_linear_regression_same_random_seed(noise_std: float) -> None:
    weights = torch.rand(16)
    assert objects_are_equal(
        LinearRegression(weights=weights, noise_std=noise_std).generate(
            (64,), rng=make_torch_generator(1)
        ),
        LinearRegression(weights=weights, noise_std=noise_std).generate(
            (64,), rng=make_torch_generator(1)
        ),
    )


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_linear_regression_different_random_seeds(noise_std: float) -> None:
    weights = torch.rand(16)
    assert not objects_are_equal(
        LinearRegression(weights=weights, noise_std=noise_std).generate(
            (64,), rng=make_torch_generator(1)
        ),
        LinearRegression(weights=weights, noise_std=noise_std).generate(
            (64,), rng=make_torch_generator(2)
        ),
    )


def test_linear_regression_generate_targets_without_noise() -> None:
    generator = LinearRegression(weights=[1.0, -2.0, 0.5], bias=3.0)
    data = generator.generate((64,), rng=make_torch_generator(1))
    x = data[ct.FEATURE]
    assert data[ct.TARGET].allclose(x[:, 0] - 2.0 * x[:, 1] + 0.5 * x[:, 2] + 3.0)


def test_linear_regression_generate_no_feature() -> None:
    data = LinearRegression(weights=[], bias=2.0).generate((3,))
    assert data[ct.TARGET].equal(torch.tensor([2.0, 2.0, 2.0]))


#########################################
#     Tests for _get_uniform_weights     #
#########################################


def test__get_uniform_weights_informative_feature_size_0() -> None:
    assert _get_uniform_weights(feature_size=10, informative_feature_size=0).equal(torch.zeros(10))


def test__get_uniform_weights_informative_feature_size_10() -> None:
    assert not _get_uniform_weights(feature_size=10, informative_feature_size=10).equal(
        torch.zeros(10)
    )


@pytest.mark.parametrize("informative_feature_size", [0, 1, 5, 8])
def test__get_uniform_weights_same_random_seed(informative_feature_size: int) -> None:
    assert objects_are_equal(
        _get_uniform_weights(
            feature_size=8,
            informative_feature_size=informative_feature_size,
            rng=make_torch_generator(1),
        ),
        _get_uniform_weights(
            feature_size=8,
            informative_feature_size=informative_feature_size,
            rng=make_torch_generator(1),
        ),
    )


@pytest.mark.parametrize("informative_feature_size", [1, 5, 8])
def test__get_uniform_weights_different_random_seeds(informative_feature_size: int) -> None:
    assert not objects_are_equal(
        _get_uniform_weights(
            feature_size=8,
            informative_feature_size=informative_feature_size,
            rng=make_torch_generator(1),
        ),
        _get_uniform_weights(
            feature_size=8,
            informative_feature_size=informative_feature_size,
            rng=make_torch_generator(2),
        ),
    )


def test_linear_regression_noise_on_target() -> None:
    # Regression test: the noise was added to the features instead of the targets.
    weights = torch.tensor([1.0, -2.0])
    data = LinearRegression(weights=weights, noise_std=1.0).generate(
        (50,), rng=make_torch_generator(1)
    )
    assert not torch.allclose(data["target"], data["feature"] @ weights)


def test_linear_regression_not_finite_bias() -> None:
    with pytest.raises(ValueError, match=r"bias must be finite"):
        LinearRegression(weights=[1.0], bias=math.nan)


@pytest.mark.parametrize("size", [(0,), (2, 0), (4,), (2, 3)])
def test_linear_regression_generate_size(size: tuple[int, ...]) -> None:
    data = LinearRegression(weights=[1.0], noise_std=0.1).generate(size)
    assert all(value.shape[: len(size)] == size for value in data.values())


def test_linear_regression_does_not_share_data() -> None:
    data = torch.ones(2)
    generator = LinearRegression(weights=data)
    expected = generator.generate((2,), rng=make_torch_generator(1))
    data.fill_(3.0)
    assert objects_are_equal(generator.generate((2,), rng=make_torch_generator(1)), expected)


def test_make_uniform_linear_regression_negative_feature_size() -> None:
    with pytest.raises(ValueError, match=r"feature_size must be greater than or equal to 0"):
        make_uniform_linear_regression(feature_size=-1, random_seed=1)


@pytest.mark.parametrize(
    ("feature_size", "informative_feature_size"), [(100, -1), (3, 10), (3, 4), (0, 1)]
)
def test_make_uniform_linear_regression_incorrect_informative_feature_size(
    feature_size: int, informative_feature_size: int
) -> None:
    with pytest.raises(ValueError, match=r"informative_feature_size must be in the range"):
        make_uniform_linear_regression(
            feature_size=feature_size,
            informative_feature_size=informative_feature_size,
            random_seed=1,
        )


@pytest.mark.parametrize(("feature_size", "expected"), [(0, 0), (3, 3), (10, 10), (20, 10)])
def test_make_uniform_linear_regression_default_informative_feature_size(
    feature_size: int, expected: int
) -> None:
    generator = make_uniform_linear_regression(feature_size=feature_size, random_seed=1)
    assert torch.count_nonzero(generator._weights) == expected


@pytest.mark.parametrize(
    "kwargs", [{"feature_size": 2.0}, {"informative_feature_size": 2.0}], ids=str
)
def test_make_uniform_linear_regression_size_not_integer(kwargs: dict) -> None:
    with pytest.raises(TypeError, match=r"feature_size must be"):
        make_uniform_linear_regression(**kwargs, random_seed=1)
