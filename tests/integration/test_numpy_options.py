r"""Check that the options given as NumPy scalars can be saved."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
from coola.utils.imports import module_available

from startorch.datasets.tabular import Classification, LinearRegression
from startorch.ops import Clamp, Logit, Normalize, Pow

if module_available("numpy"):
    import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from startorch.core import Component

numpy_available = pytest.mark.skipif(not module_available("numpy"), reason="Requires numpy")


@numpy_available
@pytest.mark.parametrize(
    "factory",
    [
        lambda: Clamp(min_value=np.float32(0.5), max_value=np.int64(2)),
        lambda: Pow(np.int64(2)),
        lambda: Pow(np.float32(0.5)),
        lambda: Logit(eps=np.float32(0.1)),
        lambda: Normalize(p=np.float32(2.0)),
        lambda: LinearRegression(weights=[1.0], bias=np.float32(1.0)),
        lambda: Classification(weights=np.array([1.0, 3.0], dtype=np.float32), seed=1),
    ],
)
def test_numpy_option_configuration(factory: Callable[[], Component]) -> None:
    obj = factory()
    config = json.loads(json.dumps(obj.to_config()))
    assert repr(type(obj).resolve(config)) == repr(obj)
