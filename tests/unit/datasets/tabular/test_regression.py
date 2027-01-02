from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.core import Model
from startorch.datasets.tabular import (
    friedman1_regression,
    friedman2_regression,
    friedman3_regression,
    linear_regression,
    make_uniform_linear_regression,
    sparse_uncorrelated,
)
from startorch.datasets.tabular.regression import (
    _friedman_features,
    _make_friedman1,
    _make_friedman2,
    _make_friedman3,
    _make_sparse_uncorrelated,
)

if TYPE_CHECKING:
    from collections.abc import Callable


#########################################
#     Tests for regression datasets     #
#########################################


def test_linear_regression_batch() -> None:
    batch = linear_regression(weights=[1.0, 2.0]).sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.float32),
        "feature": (torch.Size([4, 2]), torch.float32),
    }


def test_linear_regression_no_example() -> None:
    assert linear_regression(weights=[1.0, 2.0]).sample(0, rng=1)["target"].shape[0] == 0


def test_linear_regression_same_seed() -> None:
    model = linear_regression(weights=[1.0, 2.0])
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_linear_regression_different_seeds() -> None:
    model = linear_regression(weights=[1.0, 2.0])
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_linear_regression_config_round_trip() -> None:
    model = linear_regression(weights=[1.0, 2.0])
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_friedman1_batch() -> None:
    batch = friedman1_regression().sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.float32),
        "feature": (torch.Size([4, 10]), torch.float32),
    }


def test_friedman1_no_example() -> None:
    assert friedman1_regression().sample(0, rng=1)["target"].shape[0] == 0


def test_friedman1_same_seed() -> None:
    model = friedman1_regression()
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_friedman1_different_seeds() -> None:
    model = friedman1_regression()
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_friedman1_config_round_trip() -> None:
    model = friedman1_regression()
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_friedman2_batch() -> None:
    batch = friedman2_regression().sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.float32),
        "feature": (torch.Size([4, 4]), torch.float32),
    }


def test_friedman2_no_example() -> None:
    assert friedman2_regression().sample(0, rng=1)["target"].shape[0] == 0


def test_friedman2_same_seed() -> None:
    model = friedman2_regression()
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_friedman2_different_seeds() -> None:
    model = friedman2_regression()
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_friedman2_config_round_trip() -> None:
    model = friedman2_regression()
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_friedman3_batch() -> None:
    batch = friedman3_regression().sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.float32),
        "feature": (torch.Size([4, 4]), torch.float32),
    }


def test_friedman3_no_example() -> None:
    assert friedman3_regression().sample(0, rng=1)["target"].shape[0] == 0


def test_friedman3_same_seed() -> None:
    model = friedman3_regression()
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_friedman3_different_seeds() -> None:
    model = friedman3_regression()
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_friedman3_config_round_trip() -> None:
    model = friedman3_regression()
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_sparse_uncorrelated_batch() -> None:
    batch = sparse_uncorrelated().sample(4, rng=1)
    assert {name: (value.shape, value.dtype) for name, value in batch.items()} == {
        "target": (torch.Size([4]), torch.float32),
        "feature": (torch.Size([4, 4]), torch.float32),
    }


def test_sparse_uncorrelated_no_example() -> None:
    assert sparse_uncorrelated().sample(0, rng=1)["target"].shape[0] == 0


def test_sparse_uncorrelated_same_seed() -> None:
    model = sparse_uncorrelated()
    first, second = model.sample(4, rng=1), model.sample(4, rng=1)
    assert objects_are_equal(first, second)


def test_sparse_uncorrelated_different_seeds() -> None:
    model = sparse_uncorrelated()
    assert not objects_are_equal(model.sample(8, rng=1), model.sample(8, rng=2))


def test_sparse_uncorrelated_config_round_trip() -> None:
    model = sparse_uncorrelated()
    resolved = type(model).resolve(model.to_config())
    assert objects_are_equal(resolved.sample(4, rng=1), model.sample(4, rng=1))


def test_linear_regression_target() -> None:
    batch = linear_regression(weights=[1.0, 2.0], bias=3.0).sample(4, rng=1)
    assert torch.allclose(batch["target"], batch["feature"] @ torch.tensor([1.0, 2.0]) + 3.0)


def test_linear_regression_noise() -> None:
    batch = linear_regression(weights=[0.0], noise_std=2.0).sample(20000, rng=1)
    assert batch["target"].std().item() == pytest.approx(2.0, abs=0.05)


def test_linear_regression_integer_weights() -> None:
    batch = linear_regression(weights=[1, 0]).sample(4, rng=1)
    assert torch.equal(batch["target"], batch["feature"][:, 0])


def test_linear_regression_copies_weights() -> None:
    weights = torch.ones(2)
    model = linear_regression(weights=weights)
    weights.zero_()
    assert model.sample(4, rng=1)["target"].abs().sum().item() > 0


def test_friedman1_target() -> None:
    batch = friedman1_regression().sample(8, rng=1)
    x = batch["feature"]
    expected = (
        10 * torch.sin(math.pi * x[:, 0] * x[:, 1])
        + 20 * (x[:, 2] - 0.5) ** 2
        + 10 * x[:, 3]
        + 5 * x[:, 4]
    )
    assert torch.allclose(batch["target"], expected)


def test_friedman2_target() -> None:
    batch = friedman2_regression().sample(8, rng=1)
    x = batch["feature"]
    expected = (x[:, 0] ** 2 + (x[:, 1] * x[:, 2] - 1 / (x[:, 1] * x[:, 3])) ** 2).sqrt()
    assert torch.allclose(batch["target"], expected)


def test_friedman3_target() -> None:
    batch = friedman3_regression().sample(8, rng=1)
    x = batch["feature"]
    expected = torch.atan((x[:, 1] * x[:, 2] - 1 / (x[:, 1] * x[:, 3])) / x[:, 0])
    assert torch.allclose(batch["target"], expected)


def test_sparse_uncorrelated_target() -> None:
    batch = sparse_uncorrelated(feature_size=6).sample(8, rng=1)
    x = batch["feature"]
    expected = x[:, 0] + 2 * x[:, 1] - 2 * x[:, 2] - 1.5 * x[:, 3]
    assert torch.allclose(batch["target"], expected)


def test_linear_regression_matrix_weights() -> None:
    with pytest.raises(ValueError, match=r"weights"):
        linear_regression(weights=[[1.0]])


def test_linear_regression_infinite_bias() -> None:
    with pytest.raises(ValueError, match=r"bias"):
        linear_regression(weights=[1.0], bias=float("inf"))


def test_linear_regression_negative_noise() -> None:
    with pytest.raises(ValueError, match=r"noise_std"):
        linear_regression(weights=[1.0], noise_std=-1.0)


def test_friedman1_too_few_features() -> None:
    with pytest.raises(ValueError, match=r"feature_size"):
        friedman1_regression(feature_size=4)


def test_friedman2_too_few_features() -> None:
    with pytest.raises(ValueError, match=r"feature_size"):
        friedman2_regression(feature_size=3)


def test_friedman3_too_few_features() -> None:
    with pytest.raises(ValueError, match=r"feature_size"):
        friedman3_regression(feature_size=3)


def test_sparse_uncorrelated_too_few_features() -> None:
    with pytest.raises(ValueError, match=r"feature_size"):
        sparse_uncorrelated(feature_size=3)


####################################################
#     Tests for make_uniform_linear_regression     #
####################################################


def test_make_uniform_linear_regression_informative_weights() -> None:
    model = make_uniform_linear_regression(feature_size=20, random_seed=1)
    assert model._get_repr_args()["weights"].count_nonzero().item() == 10


def test_make_uniform_linear_regression_same_seed() -> None:
    first = make_uniform_linear_regression(feature_size=5, random_seed=1)
    second = make_uniform_linear_regression(feature_size=5, random_seed=1)
    assert torch.equal(first._get_repr_args()["weights"], second._get_repr_args()["weights"])


def test_make_uniform_linear_regression_too_many_informative() -> None:
    with pytest.raises(ValueError, match=r"lower or equal"):
        make_uniform_linear_regression(feature_size=2, informative_feature_size=3, random_seed=1)


def test_make_uniform_linear_regression_incorrect_size() -> None:
    with pytest.raises(ValueError, match=r"feature_size"):
        make_uniform_linear_regression(feature_size=0, random_seed=1)


########################################
#     Tests for _friedman_features     #
########################################


def test_friedman_features_ranges() -> None:
    values = _friedman_features(5).sample(1000, rng=1)
    low = torch.tensor([0.0, 40 * math.pi, 0.0, 1.0, 0.0])
    high = torch.tensor([100.0, 560 * math.pi, 1.0, 11.0, 1.0])
    assert bool(((values >= low) & (values < high)).all())


#####################################
#     Tests for _make_variables     #
#####################################


@pytest.mark.parametrize(
    ("make", "feature", "target"),
    [
        (_make_friedman1, [0.5, 1.0, 0.5, 0.1, 0.2], 12.0),
        (_make_friedman2, [3.0, 4.0, 1.0, 1.0], 4.802343),
        (_make_friedman3, [1.0, 2.0, 1.0, 1.0], 0.9827937),
        (_make_sparse_uncorrelated, [1.0, 1.0, 1.0, 1.0, 9.0], -0.5),
    ],
)
def test_make_variables_target(make: Callable, feature: list, target: float) -> None:
    _, expr = make(len(feature))
    value = Model({"feature": torch.tensor(feature), "target": expr}).sample(1, rng=1)
    assert objects_are_allclose(value["target"], torch.tensor([target]))


@pytest.mark.parametrize(
    "make",
    [_make_friedman1, _make_friedman2, _make_friedman3, _make_sparse_uncorrelated],
)
def test_make_variables_feature_shape(make: Callable) -> None:
    feature, _ = make(7)
    assert feature.sample(2, rng=1).shape == (2, 7)
