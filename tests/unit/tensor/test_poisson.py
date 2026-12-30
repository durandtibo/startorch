from __future__ import annotations

from startorch.tensor import Poisson

#############################
#     Tests for Poisson     #
#############################


def test_poisson_repr() -> None:
    assert repr(Poisson(rate=2.0)) == "Poisson(\n  (rate): 2.0\n)"
