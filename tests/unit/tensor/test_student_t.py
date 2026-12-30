from __future__ import annotations

import pytest
import torch
from coola.random import make_torch_generator

from startorch.tensor import StudentT, Uniform

##############################
#     Tests for StudentT     #
##############################


def test_student_t_repr() -> None:
    assert repr(StudentT(3.0)) == "StudentT(df=3.0, loc=0.0, scale=1.0)"


@pytest.mark.parametrize("size", [(4,), (2, 3, 1), (0, 3)])
def test_student_t_generate_shape(size: tuple[int, ...]) -> None:
    assert StudentT().generate(size).shape == size


def test_student_t_generate_loc_and_scale() -> None:
    assert torch.allclose(
        StudentT(3.0, 1.0, 2.0).generate((10,), rng=make_torch_generator(1)),
        StudentT(3.0).generate((10,), rng=make_torch_generator(1)) * 2.0 + 1.0,
    )


def test_student_t_generate_small_df_finite() -> None:
    values = StudentT(0.5).generate((1000,), rng=make_torch_generator(1))
    assert torch.all(values.isfinite())


def test_student_t_generate_parameter_generators() -> None:
    generator = StudentT(Uniform(1.0, 2.0), Uniform(), Uniform(1.0, 2.0))
    assert generator.generate((10,), rng=make_torch_generator(1)).shape == (10,)


@pytest.mark.parametrize("name", ["df", "scale"])
def test_student_t_incorrect_parameter(name: str) -> None:
    with pytest.raises(ValueError, match=rf"All the `{name}` values have to be greater than 0"):
        StudentT(**{name: 0.0})


@pytest.mark.parametrize("name", ["df", "scale"])
def test_student_t_incorrect_sampled_parameter(name: str) -> None:
    generator = StudentT(**{name: Uniform(-2.0, -1.0)})
    with pytest.raises(ValueError, match=rf"All the `{name}` values have to be greater than 0"):
        generator.generate((4,))
