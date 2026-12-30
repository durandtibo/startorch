from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch import constants as ct
from startorch.example import CirclesClassification

SIZES = [1, 2, 4]


###########################################
#     Tests for CirclesClassification     #
###########################################


def test_circles_classification_str() -> None:
    assert str(CirclesClassification()).startswith("CirclesClassification(")


def test_circles_classification_incorrect_noise_std() -> None:
    with pytest.raises(
        ValueError,
        match=r"noise_std must be greater than or equal to 0",
    ):
        CirclesClassification(noise_std=-1)


@pytest.mark.parametrize("factor", [-0.1, 1.0])
def test_circles_classification_incorrect_factor(factor: float) -> None:
    with pytest.raises(ValueError, match=r"factor must be in the range \[0\.0, 1\.0\)"):
        CirclesClassification(factor=factor)


@pytest.mark.parametrize("ratio", [-0.1, 1.0])
def test_circles_classification_incorrect_ratio(ratio: float) -> None:
    with pytest.raises(ValueError, match=r"ratio must be in the range \[0\.0, 1\.0\)"):
        CirclesClassification(ratio=ratio)


@pytest.mark.parametrize("batch_size", SIZES)
def test_circles_classification_generate(batch_size: int) -> None:
    data = CirclesClassification().generate((batch_size,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (batch_size,)
    assert data[ct.TARGET].dtype == torch.long
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert data[ct.FEATURE].shape == (batch_size, 2)
    assert data[ct.FEATURE].dtype == torch.float


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
@pytest.mark.parametrize("shuffle", [True, False])
def test_circles_classification_generate_same_random_seed(noise_std: float, shuffle: bool) -> None:
    generator = CirclesClassification(noise_std=noise_std, shuffle=shuffle)
    assert objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_circles_classification_generate_different_random_seeds(noise_std: float) -> None:
    generator = CirclesClassification(noise_std=noise_std)
    assert not objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(2)),
    )


def test_circles_classification() -> None:
    data = CirclesClassification().generate((100,))
    assert isinstance(data, dict)
    assert len(data) == 2
    targets = data[ct.TARGET]
    assert isinstance(targets, torch.Tensor)
    assert targets.shape == (100,)
    assert targets.dtype == torch.long
    assert targets.sum() == 50
    assert targets.min() >= 0
    assert targets.max() <= 1

    features = data[ct.FEATURE]
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert features.shape == (100, 2)
    assert features.dtype == torch.float
    assert features.min() >= -1.0
    assert features.max() <= 1.0


def test_circles_classification_shuffle_false() -> None:
    data = CirclesClassification(shuffle=False).generate((10,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert objects_are_equal(data[ct.TARGET], torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]))

    features = data[ct.FEATURE]
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert features.shape == (10, 2)
    assert features.dtype == torch.float
    assert features.min() >= -1.0
    assert features.max() <= 1.0


@pytest.mark.parametrize("factor", [0.2, 0.5, 0.8])
def test_circles_classification_factor(factor: float) -> None:
    data = CirclesClassification(factor=factor).generate((100,))
    assert isinstance(data, dict)
    assert len(data) == 2
    targets = data[ct.TARGET]
    assert isinstance(targets, torch.Tensor)
    assert targets.shape == (100,)
    assert targets.dtype == torch.long
    assert targets.sum() == 50
    assert targets.min() >= 0
    assert targets.max() <= 1

    features = data[ct.FEATURE]
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert features.shape == (100, 2)
    assert features.dtype == torch.float
    assert features.min() >= -1.0
    assert features.max() <= 1.0


@pytest.mark.parametrize("num_examples", SIZES)
def test_circles_classification_num_examples(num_examples: int) -> None:
    data = CirclesClassification().generate((num_examples,))
    assert len(data) == 2
    assert data[ct.TARGET].shape[0] == num_examples
    assert data[ct.FEATURE].shape[0] == num_examples


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_circles_classification_same_random_seed(noise_std: float) -> None:
    assert objects_are_equal(
        CirclesClassification(noise_std=noise_std).generate((64,), rng=make_torch_generator(1)),
        CirclesClassification(noise_std=noise_std).generate((64,), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_circles_classification_different_random_seeds(noise_std: float) -> None:
    assert not objects_are_equal(
        CirclesClassification(noise_std=noise_std).generate((64,), rng=make_torch_generator(1)),
        CirclesClassification(noise_std=noise_std).generate((64,), rng=make_torch_generator(2)),
    )


def test_circles_incorrect_shuffle() -> None:
    with pytest.raises(TypeError, match=r"shuffle must be"):
        CirclesClassification(shuffle="no")


@pytest.mark.parametrize("size", [(0,), (2, 0), (4,), (2, 3)])
def test_circles_classification_generate_size(size: tuple[int, ...]) -> None:
    data = CirclesClassification(noise_std=0.1).generate(size)
    assert all(value.shape[: len(size)] == size for value in data.values())
