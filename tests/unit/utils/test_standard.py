from __future__ import annotations

import math

import pytest
import torch

from startorch.utils.standard import (
    CAUCHY,
    EXPONENTIAL,
    HALF_CAUCHY,
    HALF_NORMAL,
    LAPLACE,
    NORMAL,
    Law,
    invert_uniform,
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


@pytest.mark.parametrize(("low", "high"), [(-1.0, 1.0), (9.0, 10.0), (-10.0, -9.0)])
def test_invert_uniform_stays_in_bounds(low: float, high: float) -> None:
    uniform = torch.linspace(0.001, 0.999, 1000, dtype=torch.float64)
    values = invert_uniform(
        NORMAL,
        uniform,
        torch.tensor(low, dtype=torch.float64),
        torch.tensor(high, dtype=torch.float64),
    )
    assert torch.all((values >= low) & (values <= high))
