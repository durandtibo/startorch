from __future__ import annotations

import numpy as np
import pytest
import torch
from coola.equality import objects_are_equal

from startorch.plot.utils import prepare_features, prepare_lines, prepare_values
from startorch.tensor import Full, Uniform
from startorch.utils.seed import get_torch_generator

######################################
#     Tests for prepare_features     #
######################################


def test_prepare_features() -> None:
    assert objects_are_equal(
        prepare_features(torch.zeros(1, 2)),
        (np.zeros((1, 2), dtype=np.float32), ["feature 0", "feature 1"]),
    )


def test_prepare_features_names() -> None:
    assert prepare_features(torch.zeros(1, 2), ("a", "b"))[1] == ["a", "b"]


def test_prepare_features_incorrect_dims() -> None:
    with pytest.raises(RuntimeError, match=r"Expected a 2D array/tensor"):
        prepare_features(torch.zeros(2))


def test_prepare_features_incorrect_names() -> None:
    with pytest.raises(RuntimeError, match=r"does not match with the number of"):
        prepare_features(torch.zeros(1, 2), ["a"])


####################################
#     Tests for prepare_values     #
####################################


def test_prepare_values() -> None:
    values = prepare_values(
        Full(1.0), seq_len=3, batch_size=2, num_batches=2, feature_size=2, rng=1
    )
    assert objects_are_equal(values, np.ones(24, dtype=np.float32))


def test_prepare_values_scale() -> None:
    values = prepare_values(
        Full(1.0), seq_len=1, batch_size=1, num_batches=1, feature_size=1, rng=1, scale="log"
    )
    assert objects_are_equal(values, np.zeros(1, dtype=np.float32))


def test_prepare_values_seed_or_generator() -> None:
    kwargs = {"seq_len": 3, "batch_size": 2, "num_batches": 1, "feature_size": 1}
    assert objects_are_equal(
        prepare_values(Uniform(), rng=1, **kwargs),
        prepare_values(Uniform(), rng=get_torch_generator(1), **kwargs),
    )


###################################
#     Tests for prepare_lines     #
###################################


def test_prepare_lines_one_line_per_feature() -> None:
    lines = prepare_lines(Full(1.0), seq_len=4, batch_size=2, num_batches=3, feature_size=5, rng=1)
    assert [line.shape for line in lines] == [(4,)] * 30
