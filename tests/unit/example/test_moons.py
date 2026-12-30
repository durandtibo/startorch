from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch import constants as ct
from startorch.example import MoonsClassification

SIZES = [1, 2, 4]


#########################################
#     Tests for MoonsClassification     #
#########################################


def test_moons_classification_str() -> None:
    assert str(MoonsClassification()).startswith("MoonsClassification(")


def test_moons_classification_incorrect_noise_std() -> None:
    with pytest.raises(
        ValueError,
        match=r"noise_std must be greater than or equal to 0",
    ):
        MoonsClassification(noise_std=-1)


@pytest.mark.parametrize("ratio", [-0.1, 1.0])
def test_moons_classification_incorrect_ratio(ratio: float) -> None:
    with pytest.raises(ValueError, match=r"ratio must be in the range \[0\.0, 1\.0\)"):
        MoonsClassification(ratio=ratio)


@pytest.mark.parametrize("batch_size", SIZES)
def test_moons_classification_generate(batch_size: int) -> None:
    data = MoonsClassification().generate((batch_size,))
    assert isinstance(data, dict)
    assert len(data) == 2
    targets = data[ct.TARGET]
    assert isinstance(targets, torch.Tensor)
    assert targets.shape == (batch_size,)
    assert targets.dtype == torch.long
    assert targets.min() >= 0
    assert targets.max() <= 1

    features = data[ct.FEATURE]
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert features.shape == (batch_size, 2)
    assert features.dtype == torch.float
    assert features.min() >= -1.0
    assert features.max() <= 2.0


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
@pytest.mark.parametrize("shuffle", [True, False])
def test_moons_classification_generate_same_random_seed(noise_std: float, shuffle: bool) -> None:
    generator = MoonsClassification(noise_std=noise_std, shuffle=shuffle)
    assert objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
def test_moons_classification_generate_different_random_seeds(noise_std: float) -> None:
    generator = MoonsClassification(noise_std=noise_std)
    assert not objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(2)),
    )


def test_moons_classification() -> None:
    data = MoonsClassification().generate((100,))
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
    assert features.max() <= 2.0


def test_moons_classification_shuffle_false() -> None:
    data = MoonsClassification(shuffle=False).generate((10,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert objects_are_equal(
        data[ct.TARGET], torch.Tensor(torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]))
    )

    features = data[ct.FEATURE]
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert features.shape == (10, 2)
    assert features.dtype == torch.float
    assert features.min() >= -1.0
    assert features.max() <= 2.0


def test_moons_classification_ratio_0_2() -> None:
    data = MoonsClassification(shuffle=False, ratio=0.2).generate((10,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert objects_are_equal(data[ct.TARGET], torch.tensor([0, 0, 1, 1, 1, 1, 1, 1, 1, 1]))

    features = data[ct.FEATURE]
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert features.shape == (10, 2)
    assert features.dtype == torch.float
    assert features.min() >= -1.0
    assert features.max() <= 2.0


@pytest.mark.parametrize("num_examples", SIZES)
def test_moons_classification_num_examples(num_examples: int) -> None:
    data = MoonsClassification().generate((num_examples,))
    assert len(data) == 2
    assert data[ct.TARGET].shape[0] == num_examples
    assert data[ct.FEATURE].shape[0] == num_examples


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
@pytest.mark.parametrize("shuffle", [True, False])
def test_moons_classification_same_random_seed(noise_std: float, shuffle: bool) -> None:
    assert objects_are_equal(
        MoonsClassification(noise_std=noise_std, shuffle=shuffle).generate(
            (64,), rng=make_torch_generator(1)
        ),
        MoonsClassification(noise_std=noise_std, shuffle=shuffle).generate(
            (64,), rng=make_torch_generator(1)
        ),
    )


@pytest.mark.parametrize(("shuffle", "noise_std"), [(True, 0.0), (True, 1.0), (False, 1.0)])
def test_moons_classification_different_random_seeds(shuffle: bool, noise_std: float) -> None:
    assert not objects_are_equal(
        MoonsClassification(noise_std=noise_std, shuffle=shuffle).generate(
            (64,), rng=make_torch_generator(1)
        ),
        MoonsClassification(noise_std=noise_std, shuffle=shuffle).generate(
            (64,), rng=make_torch_generator(2)
        ),
    )


def test_moons_incorrect_shuffle() -> None:
    with pytest.raises(TypeError, match=r"shuffle must be"):
        MoonsClassification(shuffle="no")


@pytest.mark.parametrize("size", [(0,), (2, 0), (4,), (2, 3)])
def test_moons_classification_generate_size(size: tuple[int, ...]) -> None:
    data = MoonsClassification(noise_std=0.1).generate(size)
    assert all(value.shape[: len(size)] == size for value in data.values())
