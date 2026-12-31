from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.random import make_torch_generator

from startorch import constants as ct
from startorch.example.tabular import (
    CirclesClassification,
    MoonsClassification,
    SpiralsClassification,
)
from startorch.example.tabular.two_classes import _make_spiral, _TwoCurvesClassification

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


@pytest.mark.parametrize("ratio", [-0.1, 1.1])
def test_circles_classification_incorrect_ratio(ratio: float) -> None:
    with pytest.raises(ValueError, match=r"ratio must be in the range \[0\.0, 1\.0\]"):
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


@pytest.mark.parametrize("num_examples", [2, 4, 10, 11])
def test_circles_classification_no_duplicated_point(num_examples: int) -> None:
    data = CirclesClassification(shuffle=False).generate((num_examples,))
    assert torch.unique(data[ct.FEATURE].round(decimals=4), dim=0).shape == (num_examples, 2)


@pytest.mark.parametrize("size", [(0,), (2, 0), (4,), (2, 3)])
def test_circles_classification_generate_size(size: tuple[int, ...]) -> None:
    data = CirclesClassification(noise_std=0.1).generate(size)
    assert all(value.shape[: len(size)] == size for value in data.values())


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


@pytest.mark.parametrize("ratio", [-0.1, 1.1])
def test_moons_classification_incorrect_ratio(ratio: float) -> None:
    with pytest.raises(ValueError, match=r"ratio must be in the range \[0\.0, 1\.0\]"):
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


##############################################
#     Tests for _TwoCurvesClassification     #
##############################################


class Lines(_TwoCurvesClassification):
    def _make_curves(
        self, num_first: int, num_second: int, *, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(num_first, 2, device=device), torch.ones(num_second, 2, device=device)


def test_two_curves_classification_generate() -> None:
    assert objects_are_equal(
        Lines(shuffle=False, ratio=0.5).generate((3,)),
        {
            ct.TARGET: torch.tensor([0, 0, 1]),
            ct.FEATURE: torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]]),
        },
    )


def test_two_curves_classification_abstract() -> None:
    with pytest.raises(TypeError, match=r"abstract"):
        _TwoCurvesClassification()


@pytest.mark.parametrize("noise_std", [-1.0, float("nan")])
def test_two_curves_classification_incorrect_noise_std(noise_std: float) -> None:
    with pytest.raises(ValueError, match=r"noise_std must be"):
        Lines(noise_std=noise_std)


##################################
#     Tests for _make_curves     #
##################################


def test_circles_make_curves() -> None:
    first, second = CirclesClassification(factor=0.5)._make_curves(1, 1, device=torch.device("cpu"))
    assert objects_are_equal(
        (first, second), (torch.tensor([[1.0, 0.0]]), torch.tensor([[0.5, 0.0]]))
    )


def test_circles_make_curves_excludes_the_full_turn() -> None:
    first, second = CirclesClassification(factor=0.5)._make_curves(4, 2, device=torch.device("cpu"))
    assert objects_are_allclose(
        (first, second),
        (
            torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]),
            torch.tensor([[0.5, 0.0], [-0.5, 0.0]]),
        ),
        atol=1e-6,
    )


def test_circles_make_curves_empty() -> None:
    first, second = CirclesClassification()._make_curves(0, 0, device=torch.device("cpu"))
    assert objects_are_equal((first, second), (torch.zeros(0, 2), torch.zeros(0, 2)))


def test_moons_make_curves() -> None:
    first, second = MoonsClassification()._make_curves(1, 1, device=torch.device("cpu"))
    assert objects_are_equal(
        (first, second), (torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 0.5]]))
    )


@pytest.mark.parametrize("cls", [CirclesClassification, MoonsClassification])
def test_two_curves_classification_bool_ratio(cls: type) -> None:
    with pytest.raises(TypeError, match=r"ratio must be a real number"):
        cls(ratio=False)


def test_circles_classification_bool_factor() -> None:
    with pytest.raises(TypeError, match=r"factor must be a real number"):
        CirclesClassification(factor=False)


@pytest.mark.parametrize("cls", [CirclesClassification, MoonsClassification])
@pytest.mark.parametrize(("ratio", "expected"), [(0.0, [1, 1, 1, 1]), (1.0, [0, 0, 0, 0])])
def test_two_curves_classification_single_class(
    cls: type, ratio: float, expected: list[int]
) -> None:
    data = cls(ratio=ratio).generate((4,))
    assert data[ct.TARGET].tolist() == expected


##################################
#     Tests for _make_spiral     #
##################################


def test_make_spiral() -> None:
    points = _make_spiral(3, 1.0, device=torch.device("cpu"))
    assert points.allclose(torch.tensor([[0.0, 0.0], [-0.5, 0.0], [1.0, 0.0]]), atol=1e-6)


###########################################
#     Tests for SpiralsClassification     #
###########################################


def test_spirals_classification_generate_shape() -> None:
    batch = SpiralsClassification().generate((2, 5))
    assert {key: value.shape for key, value in batch.items()} == {
        "target": (2, 5),
        "feature": (2, 5, 2),
    }


def test_spirals_classification_classes_are_opposite() -> None:
    batch = SpiralsClassification(shuffle=False).generate((10,))
    assert objects_are_equal(batch["feature"][5:], -batch["feature"][:5])


@pytest.mark.parametrize("num_turns", [0.0, math.inf])
def test_spirals_classification_incorrect_num_turns(num_turns: float) -> None:
    with pytest.raises(ValueError, match=r"num_turns"):
        SpiralsClassification(num_turns=num_turns)
