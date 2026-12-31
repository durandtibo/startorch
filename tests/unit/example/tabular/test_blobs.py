from __future__ import annotations

import numpy as np
import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.random import make_torch_generator

from startorch import constants as ct
from startorch.example.tabular import BlobsClassification, make_uniform_blobs

SIZES = [1, 2, 4]


@pytest.fixture
def centers() -> torch.Tensor:
    return torch.rand(5, 2) * 20.0 - 10.0


#########################################
#     Tests for BlobsClassification     #
#########################################


def test_blobs_classification_str(centers: torch.Tensor) -> None:
    assert str(BlobsClassification(centers=centers)).startswith("BlobsClassification(")


def test_blobs_classification_cluster_std_incorrect_shape(centers: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"centers and cluster_std do not match"):
        BlobsClassification(centers=centers, cluster_std=torch.ones(5, 4))


@pytest.mark.parametrize("batch_size", SIZES)
def test_blobs_classification_generate(centers: torch.Tensor, batch_size: int) -> None:
    data = BlobsClassification(centers=centers).generate((batch_size,))
    assert isinstance(data, dict)
    assert len(data) == 2
    targets = data[ct.TARGET]
    assert isinstance(targets, torch.Tensor)
    assert targets.shape == (batch_size,)
    assert targets.dtype == torch.long
    assert targets.min() >= 0
    assert targets.max() <= 4

    features = data[ct.FEATURE]
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert features.shape == (batch_size, 2)
    assert features.dtype == torch.float


def test_blobs_classification_generate_same_random_seed(centers: torch.Tensor) -> None:
    generator = BlobsClassification(centers=centers)
    assert objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(1)),
    )


def test_blobs_classification_generate_different_random_seeds(centers: torch.Tensor) -> None:
    generator = BlobsClassification(centers=centers)
    assert not objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(2)),
    )


@pytest.mark.parametrize("num_clusters", SIZES)
@pytest.mark.parametrize("feature_size", SIZES)
def test_make_uniform_blobs(num_clusters: int, feature_size: int) -> None:
    generator = make_uniform_blobs(
        num_clusters=num_clusters, feature_size=feature_size, random_seed=1
    )
    assert generator._centers.shape == (num_clusters, feature_size)
    assert generator._cluster_std.equal(torch.ones(num_clusters, feature_size))


def test_make_uniform_blobs_default() -> None:
    generator = make_uniform_blobs(random_seed=1)
    assert generator._centers.shape == (3, 2)
    assert generator._cluster_std.equal(torch.ones(3, 2))


def test_blobs_classification_incorrect_centers_cluster_std(centers: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"centers and cluster_std do not match"):
        BlobsClassification(centers=centers, cluster_std=torch.ones(2, 2)).generate((4,))


def test_blobs_classification(centers: torch.Tensor) -> None:
    data = BlobsClassification(centers=centers).generate((100,))
    assert isinstance(data, dict)
    assert len(data) == 2
    targets = data[ct.TARGET]
    assert isinstance(targets, torch.Tensor)
    assert targets.shape == (100,)
    assert targets.dtype == torch.long
    assert targets.min() >= 0
    assert targets.max() <= 4

    features = data[ct.FEATURE]
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert features.shape == (100, 2)
    assert features.dtype == torch.float


def test_blobs_classification_cluster_std_tensor(centers: torch.Tensor) -> None:
    data = BlobsClassification(centers=centers, cluster_std=torch.ones_like(centers)).generate(
        (100,)
    )
    assert isinstance(data, dict)
    assert len(data) == 2
    targets = data[ct.TARGET]
    assert isinstance(targets, torch.Tensor)
    assert targets.shape == (100,)
    assert targets.dtype == torch.long
    assert targets.min() >= 0
    assert targets.max() <= 4

    features = data[ct.FEATURE]
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert features.shape == (100, 2)
    assert features.dtype == torch.float


@pytest.mark.parametrize("num_examples", SIZES)
def test_blobs_classification_num_examples(num_examples: int, centers: torch.Tensor) -> None:
    data = BlobsClassification(centers=centers).generate((num_examples,))
    assert len(data) == 2
    assert data[ct.TARGET].shape[0] == num_examples
    assert data[ct.FEATURE].shape[0] == num_examples


@pytest.mark.parametrize("num_centers", SIZES)
@pytest.mark.parametrize("feature_size", SIZES)
def test_blobs_classification_num_centers(num_centers: int, feature_size: int) -> None:
    data = BlobsClassification(centers=torch.rand(num_centers, feature_size)).generate((64,))
    assert isinstance(data, dict)
    assert len(data) == 2
    targets = data[ct.TARGET]
    assert isinstance(targets, torch.Tensor)
    assert targets.shape == (64,)
    assert targets.dtype == torch.long
    assert targets.min() >= 0
    assert targets.max() <= num_centers - 1

    features = data[ct.FEATURE]
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert features.shape == (64, feature_size)
    assert features.dtype == torch.float


def test_blobs_classification_1_center() -> None:
    data = BlobsClassification(centers=torch.rand(1, 4)).generate((64,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert objects_are_equal(data[ct.TARGET], torch.zeros(64, dtype=torch.long))

    features = data[ct.FEATURE]
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert features.shape == (64, 4)
    assert features.dtype == torch.float


def test_blobs_classification_same_random_seed(centers: torch.Tensor) -> None:
    assert objects_are_equal(
        BlobsClassification(centers=centers).generate((64,), rng=make_torch_generator(1)),
        BlobsClassification(centers=centers).generate((64,), rng=make_torch_generator(1)),
    )


def test_blobs_classification_different_random_seeds(centers: torch.Tensor) -> None:
    assert not objects_are_equal(
        BlobsClassification(centers=centers).generate((64,), rng=make_torch_generator(1)),
        BlobsClassification(centers=centers).generate((64,), rng=make_torch_generator(2)),
    )


@pytest.mark.parametrize("size", [(0,), (2, 0), (4,), (2, 3)])
def test_blobs_classification_generate_size(size: tuple[int, ...]) -> None:
    data = BlobsClassification(torch.zeros(3, 2)).generate(size)
    assert all(value.shape[: len(size)] == size for value in data.values())


def test_blobs_classification_centers_does_not_share_data() -> None:
    data = torch.ones(2, 2)
    generator = BlobsClassification(data)
    expected = generator.generate((4,), rng=make_torch_generator(1))
    data.fill_(3.0)
    assert objects_are_equal(generator.generate((4,), rng=make_torch_generator(1)), expected)


def test_blobs_classification_cluster_std_does_not_share_data() -> None:
    data = torch.ones(2, 2)
    generator = BlobsClassification(torch.zeros(2, 2), cluster_std=data)
    expected = generator.generate((4,), rng=make_torch_generator(1))
    data.fill_(3.0)
    assert objects_are_equal(generator.generate((4,), rng=make_torch_generator(1)), expected)


def test_blobs_classification_list() -> None:
    generator = BlobsClassification([[0, 0]], cluster_std=[[1e-12, 1e-12]])
    assert objects_are_allclose(
        generator.generate((2,)),
        {"target": torch.tensor([0, 0]), "feature": torch.zeros(2, 2)},
    )


def test_blobs_classification_integer_centers_keep_float_std() -> None:
    generator = BlobsClassification([[0, 0]], cluster_std=0.5)
    assert "0.5" in repr(generator)


@pytest.mark.parametrize("centers", [torch.ones(3), torch.ones(2, 3, 4)])
def test_blobs_classification_centers_not_2d(centers: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"`centers` has to be a 2D tensor"):
        BlobsClassification(centers)


def test_blobs_classification_no_center() -> None:
    with pytest.raises(ValueError, match=r"at least one center"):
        BlobsClassification(torch.ones(0, 3))


def test_blobs_classification_centers_not_finite() -> None:
    with pytest.raises(ValueError, match=r"All the `centers` values have to be finite"):
        BlobsClassification([[0.0, float("inf")]])


@pytest.mark.parametrize("cluster_std", [0.0, -1.0])
def test_blobs_classification_cluster_std_not_positive(cluster_std: float) -> None:
    with pytest.raises(ValueError, match=r"All the `cluster_std` values have to be greater than 0"):
        BlobsClassification(torch.ones(2, 3), cluster_std=cluster_std)


def test_blobs_classification_cluster_std_tensor_not_positive() -> None:
    with pytest.raises(ValueError, match=r"All the `cluster_std` values have to be greater than 0"):
        BlobsClassification(torch.ones(2, 3), cluster_std=torch.zeros(2, 3))


@pytest.mark.parametrize("cluster_std", [float("inf"), float("nan")])
def test_blobs_classification_cluster_std_not_finite(cluster_std: float) -> None:
    with pytest.raises(ValueError, match=r"All the `cluster_std` values have to be finite"):
        BlobsClassification(torch.ones(2, 3), cluster_std=cluster_std)


def test_blobs_classification_cluster_std_numpy_scalar() -> None:
    generator = BlobsClassification(torch.ones(2, 3), cluster_std=np.float32(0.5))
    assert generator.generate((4,))["feature"].shape == (4, 3)


def test_blobs_classification_cluster_std_bool() -> None:
    with pytest.raises(TypeError, match=r"`cluster_std` has to be a number or a tensor"):
        BlobsClassification(torch.ones(2, 3), cluster_std=True)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"num_clusters": 0}, r"num_clusters must be greater than or equal to 1"),
        ({"feature_size": -1}, r"feature_size must be greater than or equal to 0"),
    ],
)
def test_make_uniform_blobs_incorrect_size(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make_uniform_blobs(**kwargs, random_seed=1)


@pytest.mark.parametrize(
    ("num_examples", "expected"),
    [(0, [0, 0, 0]), (1, [1, 0, 0]), (6, [2, 2, 2]), (7, [3, 2, 2])],
)
def test_blobs_classification_balanced_classes(num_examples: int, expected: list[int]) -> None:
    generator = BlobsClassification(torch.zeros(3, 2))
    targets = generator.generate((num_examples,), rng=make_torch_generator(1))[ct.TARGET]
    assert torch.bincount(targets, minlength=3).tolist() == expected


def test_blobs_classification_examples_of_their_center() -> None:
    centers = torch.tensor([[0.0, 0.0], [100.0, 100.0], [-100.0, -100.0]])
    batch = BlobsClassification(centers, cluster_std=1e-3).generate(
        (10,), rng=make_torch_generator(1)
    )
    assert torch.allclose(batch[ct.FEATURE], centers[batch[ct.TARGET]], atol=1e-2)


@pytest.mark.parametrize(
    ("centers", "cluster_std", "name"),
    [([[1e39]], [[1.0]], "centers"), ([[0.0]], [[1e39]], "cluster_std")],
)
def test_blobs_classification_overflow_of_the_default_dtype(
    centers: list, cluster_std: list, name: str
) -> None:
    generator = BlobsClassification(
        torch.tensor(centers, dtype=torch.float64),
        cluster_std=torch.tensor(cluster_std, dtype=torch.float64),
    )
    with pytest.raises(ValueError, match=rf"All the `{name}` values have to be finite"):
        generator.generate((2,))
