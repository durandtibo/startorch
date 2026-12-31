from __future__ import annotations

import math

import pytest
import torch
from coola.random import make_torch_generator

from startorch.random.laws import (
    CAUCHY,
    EXPONENTIAL,
    HALF_CAUCHY,
    HALF_NORMAL,
    LAPLACE,
    NORMAL,
    Law,
    _invert_uniform,
    invert_uniform,
    sample_between,
    sample_truncated,
)

LAWS = [NORMAL, HALF_NORMAL, CAUCHY, HALF_CAUCHY, EXPONENTIAL]

#########################
#     Tests for Law     #
#########################


@pytest.mark.parametrize(
    ("law", "value"),
    [
        (NORMAL, 0.8413447460685429),
        (HALF_NORMAL, 0.6826894921370859),
        (CAUCHY, 0.75),
        (HALF_CAUCHY, 0.5),
        (EXPONENTIAL, 0.6321205588285577),
    ],
)
def test_law_cdf(law: Law, value: float) -> None:
    assert law.cdf(torch.tensor(1.0, dtype=torch.float64)).item() == pytest.approx(value)


@pytest.mark.parametrize("law", LAWS)
def test_law_sf_complements_cdf(law: Law) -> None:
    z = torch.tensor([0.1, 1.0, 3.0], dtype=torch.float64)
    assert torch.allclose(law.cdf(z) + law.sf(z), torch.ones(3, dtype=torch.float64))


@pytest.mark.parametrize("law", LAWS)
def test_law_icdf_inverts_cdf(law: Law) -> None:
    z = torch.tensor([0.1, 1.0, 3.0], dtype=torch.float64)
    assert torch.allclose(law.icdf(law.cdf(z)), z)


@pytest.mark.parametrize("law", LAWS)
def test_law_isf_inverts_sf(law: Law) -> None:
    z = torch.tensor([0.1, 1.0, 9.0], dtype=torch.float64)
    assert torch.allclose(law.isf(law.sf(z)), z)


def test_law_normal_far_tail() -> None:
    value = NORMAL.sf(torch.tensor(9.0, dtype=torch.float64)).item()
    assert value == pytest.approx(1.128588405953841e-19, rel=1e-6, abs=0.0)


def test_law_cauchy_far_tail() -> None:
    value = CAUCHY.cdf(torch.tensor(-1e20, dtype=torch.float64)).item()
    assert value == pytest.approx(3.183098861837907e-21, rel=1e-6, abs=0.0)


######################################
#     Tests for sample_truncated     #
######################################


def test_sample_truncated_shape_and_dtype() -> None:
    values = sample_truncated(
        NORMAL, loc=0.0, scale=1.0, min_value=-1.0, max_value=1.0, size=(2, 3)
    )
    assert (values.shape, values.dtype) == ((2, 3), torch.float32)


def test_sample_truncated_default_dtype() -> None:
    torch.set_default_dtype(torch.float64)
    try:
        values = sample_truncated(
            NORMAL, loc=0.0, scale=1.0, min_value=-1.0, max_value=1.0, size=(2,)
        )
    finally:
        torch.set_default_dtype(torch.float32)
    assert values.dtype == torch.float64


@pytest.mark.parametrize(
    ("law", "min_value", "max_value"),
    [
        (NORMAL, 9.0, 10.0),
        (NORMAL, -10.0, -9.0),
        (HALF_NORMAL, 9.0, 10.0),
        (CAUCHY, 1e12, 2e12),
        (HALF_CAUCHY, 1e12, 2e12),
        (EXPONENTIAL, 100.0, 101.0),
    ],
)
def test_sample_truncated_far_tail(law: Law, min_value: float, max_value: float) -> None:
    values = sample_truncated(
        law,
        loc=0.0,
        scale=1.0,
        min_value=min_value,
        max_value=max_value,
        size=(1000,),
        rng=make_torch_generator(1),
    )
    assert values.unique().numel() > 100


def test_sample_truncated_tensor_parameters() -> None:
    values = sample_truncated(
        NORMAL,
        loc=torch.tensor([0.0, 100.0]),
        scale=torch.ones(2),
        min_value=torch.tensor([-1.0, 99.0]),
        max_value=torch.tensor([1.0, 101.0]),
        size=(2,),
        rng=make_torch_generator(1),
    )
    assert torch.equal(values > 50.0, torch.tensor([False, True]))


def test_sample_truncated_degenerate_interval() -> None:
    values = sample_truncated(NORMAL, loc=0.0, scale=1.0, min_value=2.0, max_value=2.0, size=(3,))
    assert torch.equal(values, torch.tensor([2.0, 2.0, 2.0]))


def test_sample_truncated_same_random_seed() -> None:
    kwargs = {"loc": 0.0, "scale": 1.0, "min_value": 0.0, "max_value": 1.0, "size": (10,)}
    assert torch.equal(
        sample_truncated(NORMAL, rng=make_torch_generator(1), **kwargs),
        sample_truncated(NORMAL, rng=make_torch_generator(1), **kwargs),
    )


def test_sample_truncated_no_probability_mass() -> None:
    with pytest.raises(ValueError, match=r"no representable probability mass"):
        sample_truncated(NORMAL, loc=0.0, scale=1.0, min_value=50.0, max_value=51.0, size=(3,))


#####################################
#     Tests for _invert_uniform     #
#####################################


@pytest.mark.parametrize(("min_value", "max_value"), [(-1.0, 1.0), (9.0, 10.0), (0.5, 0.5001)])
def test_invert_uniform_stays_in_bounds(min_value: float, max_value: float) -> None:
    values = _invert_uniform(
        NORMAL,
        loc=0.0,
        scale=1.0,
        min_value=min_value,
        max_value=max_value,
        size=(10000,),
        rng=make_torch_generator(1),
    )
    # the clamp of sample_truncated only absorbs rounding errors
    tolerance = 1e-6 * (max_value - min_value)
    assert torch.all((values >= min_value - tolerance) & (values <= max_value + tolerance))


def test_invert_uniform_dtype() -> None:
    values = _invert_uniform(
        EXPONENTIAL, loc=0.0, scale=1.0, min_value=0.0, max_value=math.inf, size=(3,)
    )
    assert values.dtype == torch.float64


####################################
#     Tests for sample_between     #
####################################


@pytest.mark.parametrize(
    ("min_value", "max_value"),
    [(None, None), (torch.zeros(100), None), (None, torch.zeros(100))],
)
def test_sample_between_shape(
    min_value: torch.Tensor | None, max_value: torch.Tensor | None
) -> None:
    values = sample_between(
        NORMAL, torch.zeros(100), torch.ones(100), min_value=min_value, max_value=max_value
    )
    assert values.shape == (100,)


def test_sample_between_incorrect_order() -> None:
    with pytest.raises(ValueError, match=r"`min_value` that is higher than"):
        sample_between(
            NORMAL,
            torch.zeros(2),
            torch.ones(2),
            min_value=torch.ones(2),
            max_value=torch.zeros(2),
        )


def test_sample_between_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"Incorrect shapes"):
        sample_between(NORMAL, torch.zeros(2), torch.ones(2), min_value=torch.ones(3))


#############################
#     Tests for LAPLACE     #
#############################


@pytest.mark.parametrize(
    ("z", "probability"), [(-1.0, 0.18393972058572117), (0.0, 0.5), (1.0, 0.8160602794142788)]
)
def test_laplace_law_cdf(z: float, probability: float) -> None:
    value = LAPLACE.cdf(torch.tensor(z, dtype=torch.float64))
    assert value.item() == pytest.approx(probability)


@pytest.mark.parametrize("z", [-30.0, -1.0, 0.0, 1.0])
def test_laplace_law_icdf_inverts_cdf(z: float) -> None:
    value = torch.tensor(z, dtype=torch.float64)
    assert LAPLACE.icdf(LAPLACE.cdf(value)).item() == pytest.approx(z, abs=1e-12)


@pytest.mark.parametrize("z", [-1.0, 0.0, 1.0, 30.0])
def test_laplace_law_isf_inverts_sf(z: float) -> None:
    value = torch.tensor(z, dtype=torch.float64)
    assert LAPLACE.isf(LAPLACE.sf(value)).item() == pytest.approx(z, abs=1e-12)


def test_sample_truncated_dtype() -> None:
    values = sample_truncated(
        NORMAL,
        loc=0.0,
        scale=1.0,
        min_value=-1.0,
        max_value=1.0,
        size=(3,),
        dtype=torch.float64,
    )
    assert values.dtype == torch.float64


####################################
#     Tests for invert_uniform     #
####################################


def test_invert_uniform_upper_tail() -> None:
    value = invert_uniform(
        NORMAL,
        torch.tensor(0.5, dtype=torch.float64),
        torch.tensor(10.0, dtype=torch.float64),
        torch.tensor(math.inf, dtype=torch.float64),
    )
    assert 10.0 < value.item() < 10.2


def test_invert_uniform_below_support() -> None:
    value = invert_uniform(
        EXPONENTIAL,
        torch.tensor(0.5, dtype=torch.float64),
        torch.tensor(-5.0, dtype=torch.float64),
        torch.tensor(math.inf, dtype=torch.float64),
    )
    assert value.item() == pytest.approx(0.6931471805599453)
