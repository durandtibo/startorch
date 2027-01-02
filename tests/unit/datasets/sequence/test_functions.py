from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.datasets.sequence import in_context_function
from startorch.datasets.sequence.functions import (
    _function_variables,
    network_values,
    sparse_values,
    sum_of_waves,
    tree_values,
)

CLASSES = ["linear", "sparse", "tree", "gp", "network"]

###################################
#     Tests for sparse_values     #
###################################


def test_sparse_values() -> None:
    values = sparse_values.apply(
        torch.tensor([[[2.0, 3.0, 5.0]]]),
        torch.tensor([[[0.9, 0.1, 0.8]]]),
        torch.tensor([[[1.0, 1.0, 2.0]]]),
        num_active=2,
    )
    # (2 * 1 + 5 * 2) / sqrt(2)
    assert objects_are_allclose(values, torch.tensor([[8.485281]]))


#################################
#     Tests for tree_values     #
#################################


def test_tree_values_two_levels() -> None:
    values = tree_values.apply(
        torch.tensor([[[1.0, -1.0]]]),
        torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]]),
        torch.zeros(1, 1, 2),
        torch.tensor([[[10.0, 11.0, 12.0, 13.0]]]),
    )
    assert values.tolist() == [[11.0]]


##################################
#     Tests for sum_of_waves     #
##################################


def test_sum_of_waves() -> None:
    values = sum_of_waves.apply(
        torch.zeros(1, 1, 1), torch.ones(1, 1, 2, 1), torch.zeros(1, 1, 2), torch.ones(1, 1, 2)
    )
    assert values.tolist() == [[2.0]]


####################################
#     Tests for network_values     #
####################################


def test_network_values() -> None:
    values = network_values.apply(
        torch.ones(1, 1, 1), torch.ones(1, 1, 4, 1), torch.zeros(1, 1, 4), torch.ones(1, 1, 4)
    )
    # 4 * tanh(1) / sqrt(4)
    assert objects_are_allclose(values, torch.tensor([[1.5231883]]))


#########################################
#     Tests for in_context_function     #
#########################################


@pytest.mark.parametrize("function_class", CLASSES)
def test_in_context_function_without_noise(function_class: str) -> None:
    model = in_context_function(function_class=function_class, noise_std=0.0)
    batch = model.sample(3, sizes={"row": 4}, rng=1)
    assert objects_are_equal(batch["target"], batch["mean"])


@pytest.mark.parametrize("function_class", CLASSES)
def test_in_context_function_one_function_per_sequence(function_class: str) -> None:
    batch = in_context_function(function_class=function_class).sample(
        3, sizes={"row": 4}, rng=1, keep="all"
    )
    assert not torch.equal(batch["mean"][0], batch["mean"][1])


def test_in_context_function_incorrect_class() -> None:
    with pytest.raises(ValueError, match=r"`function_class` has to be one of"):
        in_context_function(function_class="cubic")


def test_in_context_function_too_many_active() -> None:
    with pytest.raises(ValueError, match=r"`num_active` has to be at most 2"):
        in_context_function(function_class="sparse", feature_size=2, num_active=3)


@pytest.mark.parametrize(
    "name",
    [
        "feature_size",
        "num_active",
        "depth",
        "num_waves",
        "hidden_size",
        "noise_std",
        "length_scale",
    ],
)
def test_in_context_function_incorrect(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        in_context_function(**{name: -1})


#########################################
#     Tests for _function_variables     #
#########################################


def test_function_variables_tree() -> None:
    variables = _function_variables(
        "tree",
        size=3,
        num_active=1,
        depth=2,
        length_scale=1.0,
        num_waves=4,
        hidden_size=4,
    )
    assert list(variables) == ["feature", "scores", "thresholds", "leaves", "mean"]
