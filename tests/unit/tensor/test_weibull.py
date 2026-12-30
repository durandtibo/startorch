from __future__ import annotations

from coola.random import make_torch_generator

from startorch.tensor import Weibull

#############################
#     Tests for Weibull     #
#############################


def test_weibull_repr() -> None:
    assert repr(Weibull(2.0)) == (
        "Weibull(concentration=2.0, scale=1.0, min_value=None, max_value=None)"
    )


def test_weibull_generate_scale() -> None:
    values = Weibull(2.0, 3.0).generate((10,), rng=make_torch_generator(1))
    assert values.allclose(Weibull(2.0).generate((10,), rng=make_torch_generator(1)) * 3.0)
