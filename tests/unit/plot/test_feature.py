from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
import torch
from coola.equality import objects_are_equal
from coola.utils.imports import module_available

from startorch.plot import hist_feature
from startorch.plot.feature import _prepare_features
from startorch.testing import matplotlib_available

if module_available("matplotlib"):
    from matplotlib import pyplot as plt

##################################
#     Tests for hist_feature     #
##################################


@matplotlib_available
@pytest.mark.parametrize(
    "features",
    [
        torch.ones(2, 3),
        np.zeros((2, 3)),
        np.ones((6, 1)),
        np.ones((6, 2)),
        np.ones((6, 6)),
    ],
)
def test_hist_feature(features: torch.Tensor | np.ndarray) -> None:
    assert isinstance(hist_feature(features), plt.Figure)


@matplotlib_available
def test_hist_feature_incorrect_feature_dims_1() -> None:
    with pytest.raises(ValueError, match=r"Expected a 2D array/tensor but received 1 dimensions"):
        hist_feature(np.ones((2,)))


@matplotlib_available
def test_hist_feature_incorrect_feature_dims_3() -> None:
    with pytest.raises(ValueError, match=r"Expected a 2D array/tensor but received 3 dimensions"):
        hist_feature(np.ones((2, 3, 4)))


@matplotlib_available
def test_hist_feature_feature_names() -> None:
    assert isinstance(hist_feature(np.ones((2, 3)), feature_names=["a", "b", "c"]), plt.Figure)


@matplotlib_available
def test_hist_feature_incorrect_not_enough_feature_names() -> None:
    with pytest.raises(
        ValueError,
        match=r"The number of features \(3\) does not match with the number of feature names \(2\)",
    ):
        hist_feature(np.ones((2, 3)), feature_names=["a", "b"])


@matplotlib_available
def test_hist_feature_incorrect_too_many_feature_names() -> None:
    with pytest.raises(
        ValueError,
        match=r"The number of features \(3\) does not match with the number of feature names \(4\)",
    ):
        hist_feature(np.ones((2, 3)), feature_names=["a", "b", "c", "d"])


@patch("coola.utils.imports.package.module_available", lambda _: False)
def test_hist_feature_no_matplotlib() -> None:
    with pytest.raises(RuntimeError, match=r"'matplotlib' package is required but not installed."):
        hist_feature(np.ones((2, 3)))


@matplotlib_available
def test_hist_feature_no_feature() -> None:
    with pytest.raises(ValueError, match=r"Number of rows must be a positive integer"):
        hist_feature(torch.zeros(3, 0))


#######################################
#     Tests for _prepare_features     #
#######################################


def test_prepare_features() -> None:
    assert objects_are_equal(
        _prepare_features(torch.zeros(1, 2)),
        (np.zeros((1, 2), dtype=np.float32), ["feature 0", "feature 1"]),
    )


def test_prepare_features_names() -> None:
    assert _prepare_features(torch.zeros(1, 2), ("a", "b"))[1] == ["a", "b"]


def test_prepare_features_incorrect_dims() -> None:
    with pytest.raises(ValueError, match=r"Expected a 2D array/tensor but received 1 dimensions"):
        _prepare_features(torch.zeros(2))


def test_prepare_features_incorrect_names() -> None:
    with pytest.raises(
        ValueError,
        match=r"The number of features \(2\) does not match with the number of feature names \(1\)",
    ):
        _prepare_features(torch.zeros(1, 2), ["a"])


@pytest.mark.parametrize("ncols", [0, -1])
@matplotlib_available
def test_hist_feature_incorrect_ncols(ncols: int) -> None:
    with pytest.raises(ValueError, match=r"ncols must be greater than or equal to 1"):
        hist_feature(torch.ones(4, 2), ncols=ncols)


@matplotlib_available
def test_hist_feature_incorrect_ncols_type() -> None:
    with pytest.raises(TypeError, match=r"ncols must be"):
        hist_feature(torch.ones(4, 2), ncols=1.5)
