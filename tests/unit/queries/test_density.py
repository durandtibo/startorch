from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch import Model, laws
from startorch.core import Ref
from startorch.core.expr import make_context
from startorch.queries.density import _differs, log_joint, log_prob, resample
from startorch.queries.values import read_values

##############################
#     Tests for log_prob     #
##############################


def test_log_prob() -> None:
    density = log_prob(Model({"x": laws.Normal()}), {"x": torch.zeros(1)})
    assert objects_are_allclose(density, torch.tensor([-0.9189385]))


def test_log_prob_names() -> None:
    model = Model({"x": laws.Normal(), "y": laws.Normal(mean="x")})
    density = log_prob(model, {"x": torch.ones(1), "y": torch.ones(1)}, names=["y"])
    assert objects_are_allclose(density, torch.tensor([-0.9189385]))


def test_log_prob_missing_name() -> None:
    model = Model({"x": laws.Normal(), "y": laws.Normal()})
    with pytest.raises(ValueError, match=r"The value of 'y' is missing"):
        log_prob(model, {"x": torch.ones(1)}, names=["y"])


###############################
#     Tests for log_joint     #
###############################


def test_log_joint_verify() -> None:
    graph = Model({"x": laws.Normal(), "y": Ref("x") * 2.0}).graph
    given, context = read_values(graph, {"x": torch.zeros(2), "y": torch.tensor([0.0, 1.0])})
    assert log_joint(graph, given, context, verify=True)[1].item() == -torch.inf


##############################
#     Tests for resample     #
##############################


def test_resample() -> None:
    draws = resample(Model({"x": laws.Normal()}), "x", {"x": torch.zeros(2)}, num_samples=3, rng=1)
    assert draws.shape == (3, 2)


def test_resample_not_a_law() -> None:
    model = Model({"x": laws.Normal() * 2.0})
    with pytest.raises(NotImplementedError, match=r"it is not a law"):
        resample(model, "x", {"x": torch.zeros(2)}, num_samples=1)


##############################
#     Tests for _differs     #
##############################


def test_differs() -> None:
    context = make_context(2, rng=0, device="cpu")
    computed = torch.tensor([[1.0, 2.0], [1.0, 2.0]])
    value = torch.tensor([[1.0, 2.0], [1.0, 3.0]])
    assert _differs(computed, value, (), context).tolist() == [False, True]


def test_differs_ignores_padded_steps() -> None:
    mask = torch.tensor([[True, False]])
    context = replace(make_context(1, sizes={"time": 2}, rng=0, device="cpu"), masks={"time": mask})
    assert _differs(
        torch.tensor([[1, 2]]), torch.tensor([[1, 3]]), ("time",), context
    ).tolist() == [False]
