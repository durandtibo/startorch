r"""Check that computing the noise of several laws together, or of all the
steps of a recurrence at once, does not change the values."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import Model, laws, processes
from startorch.core import Law
from tests.integration.test_contract import CASES, sample

if TYPE_CHECKING:
    from startorch.core import Expr


def all_subclasses(cls: type) -> list[type]:
    return [item for child in cls.__subclasses__() for item in (child, *all_subclasses(child))]


def without_fusion(monkeypatch: pytest.MonkeyPatch) -> None:
    for cls in all_subclasses(Law):
        if "noise_kind" in cls.__dict__:
            monkeypatch.setattr(cls, "noise_kind", None)


@pytest.mark.parametrize("num_examples", [1, 7])
@pytest.mark.parametrize("name", CASES)
def test_same_values_without_fusion(
    name: str, num_examples: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = CASES[name]()
    fused = sample(model, num_examples)
    without_fusion(monkeypatch)
    assert objects_are_equal(sample(model, num_examples), fused, equal_nan=True)


@pytest.mark.parametrize(
    "expr",
    [
        laws.Normal(mean=laws.Uniform()),
        laws.Normal(axes=("time", "node")) + laws.Uniform(axes="time"),
        processes.Scan(
            init={"x": 0.0},
            step={"x": processes.prev("x") + laws.MultivariateNormal([0.0, 0.0], torch.eye(2))},
            output="x",
        ),
        processes.Scan(
            init={},
            step={"x": laws.Categorical([1.0, 2.0, 3.0])},
            output="x",
        ),
    ],
)
def test_same_values_of_graph_without_fusion(expr: Expr, monkeypatch: pytest.MonkeyPatch) -> None:
    model = Model({"x": expr})
    sizes = dict.fromkeys(model.axes, 5)
    fused = model.sample(3, rng=1, sizes=sizes)
    without_fusion(monkeypatch)
    assert objects_are_equal(model.sample(3, rng=1, sizes=sizes), fused)


@pytest.mark.parametrize(
    "expr",
    [
        laws.Normal(std=laws.Normal(mean=-5.0)),
        # the invalid probability makes a later law fail
        laws.Bernoulli(laws.Bernoulli(laws.Normal(mean=5.0))),
        processes.Scan(
            init={"x": -5.0},
            step={"x": laws.Normal(std=processes.prev("x"))},
            output="x",
        ),
    ],
)
def test_invalid_computed_parameter(expr: Expr) -> None:
    model = Model({"x": expr})
    sizes = dict.fromkeys(model.axes, 5)
    with pytest.raises(ValueError, match=r"All the `(std|prob)` values"):
        model.sample(3, rng=1, sizes=sizes)


@pytest.mark.parametrize("expr", [laws.Normal(mean=laws.Normal()), processes.AutoRegressive([0.5])])
def test_sample_on_meta_device(expr: Expr) -> None:
    model = Model({"x": expr})
    sizes = dict.fromkeys(model.axes, 5)
    assert model.sample(3, rng=1, sizes=sizes, device="meta")["x"].is_meta
