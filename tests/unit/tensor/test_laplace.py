from __future__ import annotations

from coola.random import make_torch_generator

from startorch.tensor import Laplace

#############################
#     Tests for Laplace     #
#############################


def test_laplace_repr() -> None:
    assert repr(Laplace()) == "Laplace(loc=0.0, scale=1.0, min_value=None, max_value=None)"


def test_laplace_generate_loc_and_scale() -> None:
    values = Laplace(1.0, 2.0).generate((10,), rng=make_torch_generator(1))
    assert values.allclose(Laplace().generate((10,), rng=make_torch_generator(1)) * 2.0 + 1.0)
