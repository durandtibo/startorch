from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch import constants as ct
from startorch.example.tabular import HypercubeClassification

SIZES = [1, 2, 4]

#############################################
#     Tests for HypercubeClassification     #
#############################################


def test_hypercube_classification_str() -> None:
    assert str(HypercubeClassification()).startswith("HypercubeClassification(")


@pytest.mark.parametrize("num_classes", [0, -1])
def test_hypercube_classification_incorrect_num_classes(num_classes: int) -> None:
    with pytest.raises(
        ValueError,
        match=r"num_classes must be greater than or equal to 1",
    ):
        HypercubeClassification(num_classes=num_classes)


def test_hypercube_classification_incorrect_feature_size() -> None:
    with pytest.raises(
        ValueError,
        match=r"feature_size must be greater than or equal to 50",
    ):
        HypercubeClassification(num_classes=50, feature_size=32)


@pytest.mark.parametrize("noise_std", [-1, -4.2])
def test_hypercube_classification_incorrect_noise_std(noise_std: float) -> None:
    with pytest.raises(
        ValueError,
        match=r"noise_std must be greater than or equal to 0",
    ):
        HypercubeClassification(noise_std=noise_std)


@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("feature_size", [5, 8, 10])
def test_hypercube_classification_generate(batch_size: int, feature_size: int) -> None:
    data = HypercubeClassification(num_classes=5, feature_size=feature_size).generate((batch_size,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (batch_size,)
    assert data[ct.TARGET].dtype == torch.long
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert data[ct.FEATURE].shape == (batch_size, feature_size)
    assert data[ct.FEATURE].dtype == torch.float


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_hypercube_classification_generate_same_random_seed(noise_std: float) -> None:
    generator = HypercubeClassification(num_classes=5, feature_size=8, noise_std=noise_std)
    assert objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_hypercube_classification_generate_different_random_seeds(noise_std: float) -> None:
    generator = HypercubeClassification(num_classes=5, feature_size=8, noise_std=noise_std)
    assert not objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(2)),
    )


def test_hypercube_classification() -> None:
    data = HypercubeClassification(num_classes=5, feature_size=8).generate((10,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (10,)
    assert data[ct.TARGET].dtype == torch.long
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert data[ct.FEATURE].shape == (10, 8)
    assert data[ct.FEATURE].dtype == torch.float


@pytest.mark.parametrize("num_examples", SIZES)
def test_hypercube_classification_num_examples(num_examples: int) -> None:
    data = HypercubeClassification().generate((num_examples,))
    assert len(data) == 2
    assert data[ct.TARGET].shape[0] == num_examples
    assert data[ct.FEATURE].shape[0] == num_examples


@pytest.mark.parametrize("num_classes", SIZES)
def test_hypercube_classification_num_classes(num_classes: int) -> None:
    targets = HypercubeClassification(num_classes=num_classes).generate((10,))[ct.TARGET]
    assert targets.min() >= 0
    assert targets.max() < num_classes


@pytest.mark.parametrize("feature_size", SIZES)
def test_hypercube_classification_feature_size(feature_size: int) -> None:
    data = HypercubeClassification(num_classes=1, feature_size=feature_size).generate((10,))
    assert data[ct.FEATURE].shape[1] == feature_size


def test_hypercube_classification_noise_std_0() -> None:
    features = HypercubeClassification(noise_std=0).generate((10,))[ct.FEATURE]
    assert features.min() == 0
    assert features.max() == 1


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_hypercube_classification_same_random_seed(noise_std: float) -> None:
    assert objects_are_equal(
        HypercubeClassification(num_classes=5, feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(1)
        ),
        HypercubeClassification(num_classes=5, feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(1)
        ),
    )


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_hypercube_classification_different_random_seeds(noise_std: float) -> None:
    assert not objects_are_equal(
        HypercubeClassification(num_classes=5, feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(1)
        ),
        HypercubeClassification(num_classes=5, feature_size=8, noise_std=noise_std).generate(
            (10,), rng=make_torch_generator(2)
        ),
    )


@pytest.mark.parametrize("size", [(0,), (2, 0), (4,), (2, 3)])
def test_hypercube_classification_generate_size(size: tuple[int, ...]) -> None:
    data = HypercubeClassification(num_classes=2, feature_size=3).generate(size)
    assert all(value.shape[: len(size)] == size for value in data.values())


def test_hypercube_classification_no_noise_by_default() -> None:
    data = HypercubeClassification(num_classes=3, feature_size=4).generate((10,))
    one_hot = torch.nn.functional.one_hot(data[ct.TARGET], num_classes=4)
    assert objects_are_equal(data[ct.FEATURE], one_hot.float())


def test_hypercube_classification_generate_vertices_without_noise() -> None:
    generator = HypercubeClassification(num_classes=4, feature_size=6)
    data = generator.generate((64,), rng=make_torch_generator(1))
    assert data[ct.FEATURE].equal(torch.nn.functional.one_hot(data[ct.TARGET], 6).float())
