from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch import constants as ct
from startorch.example.tabular import SwissRoll

SIZES = [1, 2, 4]


###############################
#     Tests for SwissRoll     #
###############################


def test_swiss_roll_str() -> None:
    assert str(SwissRoll()).startswith("SwissRoll(")


def test_swiss_roll_incorrect_noise_std() -> None:
    with pytest.raises(
        ValueError,
        match=r"noise_std must be greater than or equal to 0",
    ):
        SwissRoll(noise_std=-1)


@pytest.mark.parametrize("spin", [0, -0.1, -1.0])
def test_swiss_roll_incorrect_spin(spin: float) -> None:
    with pytest.raises(ValueError, match=r"spin must be greater than or equal to 1e-10"):
        SwissRoll(spin=spin)


@pytest.mark.parametrize("batch_size", SIZES)
def test_swiss_roll_generate(batch_size: int) -> None:
    data = SwissRoll().generate((batch_size,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (batch_size,)
    assert data[ct.TARGET].dtype == torch.float
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert data[ct.FEATURE].shape == (batch_size, 3)
    assert data[ct.FEATURE].dtype == torch.float


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
@pytest.mark.parametrize("hole", [True, False])
def test_swiss_roll_generate_same_random_seed(noise_std: float, hole: bool) -> None:
    generator = SwissRoll(noise_std=noise_std, hole=hole)
    assert objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
@pytest.mark.parametrize("hole", [True, False])
def test_swiss_roll_generate_different_random_seeds(noise_std: float, hole: bool) -> None:
    generator = SwissRoll(noise_std=noise_std, hole=hole)
    assert not objects_are_equal(
        generator.generate((64,), rng=make_torch_generator(1)),
        generator.generate((64,), rng=make_torch_generator(2)),
    )


def test_swiss_roll_generate_same_random_seed_hole() -> None:
    generator1 = SwissRoll(hole=True)
    generator2 = SwissRoll(hole=False)
    assert not objects_are_equal(
        generator1.generate((64,), rng=make_torch_generator(1)),
        generator2.generate((64,), rng=make_torch_generator(1)),
    )


def test_swiss_roll() -> None:
    data = SwissRoll().generate((64,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (64,)
    assert data[ct.TARGET].dtype == torch.float
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert data[ct.FEATURE].shape == (64, 3)
    assert data[ct.FEATURE].dtype == torch.float


@pytest.mark.parametrize("spin", [0.5, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("noise_std", [0.0, 0.5, 1.0])
def test_swiss_roll_params(spin: float, noise_std: float) -> None:
    data = SwissRoll(spin=spin, noise_std=noise_std).generate((64,))
    assert isinstance(data, dict)
    assert len(data) == 2
    assert isinstance(data[ct.TARGET], torch.Tensor)
    assert data[ct.TARGET].shape == (64,)
    assert data[ct.TARGET].dtype == torch.float
    assert isinstance(data[ct.FEATURE], torch.Tensor)
    assert data[ct.FEATURE].shape == (64, 3)
    assert data[ct.FEATURE].dtype == torch.float


@pytest.mark.parametrize("num_examples", SIZES)
def test_swiss_roll_num_examples(num_examples: int) -> None:
    data = SwissRoll().generate((num_examples,))
    assert len(data) == 2
    assert data[ct.TARGET].shape[0] == num_examples
    assert data[ct.FEATURE].shape[0] == num_examples


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
@pytest.mark.parametrize("hole", [True, False])
def test_swiss_roll_create_same_random_seed(noise_std: float, hole: bool) -> None:
    assert objects_are_equal(
        SwissRoll(noise_std=noise_std, hole=hole).generate((64,), rng=make_torch_generator(1)),
        SwissRoll(noise_std=noise_std, hole=hole).generate((64,), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("noise_std", [0.0, 1.0])
@pytest.mark.parametrize("hole", [True, False])
def test_swiss_roll_create_different_random_seeds(noise_std: float, hole: bool) -> None:
    assert not objects_are_equal(
        SwissRoll(noise_std=noise_std, hole=hole).generate((64,), rng=make_torch_generator(1)),
        SwissRoll(noise_std=noise_std, hole=hole).generate((64,), rng=make_torch_generator(2)),
    )


def test_swiss_roll_create_same_random_seed_hole() -> None:
    assert not objects_are_equal(
        SwissRoll(hole=True).generate((64,), rng=make_torch_generator(1)),
        SwissRoll(hole=False).generate((64,), rng=make_torch_generator(1)),
    )


def test_swissroll_incorrect_hole() -> None:
    with pytest.raises(TypeError, match=r"hole must be"):
        SwissRoll(hole="no")


@pytest.mark.parametrize("size", [(0,), (2, 0), (4,), (2, 3)])
def test_swiss_roll_generate_size(size: tuple[int, ...]) -> None:
    data = SwissRoll(noise_std=0.1, hole=True).generate(size)
    assert all(value.shape[: len(size)] == size for value in data.values())


def test_swiss_roll_spin_with_hole() -> None:
    with pytest.raises(ValueError, match=r"`spin` cannot be given if `hole` is True"):
        SwissRoll(spin=2.0, hole=True)


def test_swiss_roll_default_spin() -> None:
    assert objects_are_equal(
        SwissRoll().generate((8,), rng=make_torch_generator(1)),
        SwissRoll(spin=1.5).generate((8,), rng=make_torch_generator(1)),
    )


def test_swiss_roll_hole_has_no_center_corner() -> None:
    batch = SwissRoll(hole=True).generate((1000,), rng=make_torch_generator(1))
    targets, y = batch[ct.TARGET], batch[ct.FEATURE][:, 1]
    center = (targets >= 2.5 * math.pi) & (targets < 3.5 * math.pi) & (y >= 7.0) & (y < 14.0)
    assert not center.any()


@pytest.mark.parametrize("hole", [False, True])
def test_swiss_roll_generate_features_on_the_roll(hole: bool) -> None:
    data = SwissRoll(hole=hole).generate((64,), rng=make_torch_generator(1))
    t = data[ct.TARGET]
    assert data[ct.FEATURE][:, [0, 2]].allclose(torch.stack([t * t.cos(), t * t.sin()], dim=1))


@pytest.mark.parametrize("hole", [False, True])
def test_swiss_roll_generate_target_range(hole: bool) -> None:
    t = SwissRoll(hole=hole).generate((1000,), rng=make_torch_generator(1))[ct.TARGET]
    # 1.5 pi <= t < 4.5 pi
    assert torch.all((t >= 4.712) & (t < 14.138))


@pytest.mark.parametrize("hole", [False, True])
def test_swiss_roll_generate_height_range(hole: bool) -> None:
    data = SwissRoll(hole=hole).generate((1000,), rng=make_torch_generator(1))
    y = data[ct.FEATURE][:, 1]
    assert torch.all((y >= 0) & (y < 21))


def test_swiss_roll_generate_spin() -> None:
    t = SwissRoll(spin=3.0).generate((1000,), rng=make_torch_generator(1))[ct.TARGET]
    # 3 pi <= t < 9 pi
    assert torch.all((t >= 9.424) & (t < 28.275))
