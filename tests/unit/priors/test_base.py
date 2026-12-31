from __future__ import annotations

import pytest
from typing_extensions import override

from startorch import Model
from startorch.laws import Normal
from startorch.priors import Prior

###########################
#     Tests for Prior     #
###########################


class OneNormal(Prior):
    @override
    def sample(self, *, seed: int) -> Model:
        return Model({"x": Normal(mean=seed)})


def test_prior_abstract() -> None:
    with pytest.raises(TypeError, match=r"abstract"):
        Prior()


def test_prior_sample() -> None:
    assert list(OneNormal().sample(seed=1).sample(2)) == ["x"]
