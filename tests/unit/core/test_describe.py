from __future__ import annotations

from startorch import Model
from startorch.core.describe import describe_model, find_dependencies
from startorch.laws import Normal, Uniform
from startorch.processes import Scan, prev

#######################################
#     Tests for find_dependencies     #
#######################################


def test_find_dependencies_alias() -> None:
    assert find_dependencies(Model({"s": Uniform(), "x": "s"}).graph) == {"s": [], "x": ["s"]}


def test_find_dependencies_through_anonymous_expressions() -> None:
    model = Model({"a": Uniform(), "b": Uniform(), "y": Normal(mean=Normal(mean="a") + "b")})
    assert find_dependencies(model.graph)["y"] == ["a", "b"]


def test_find_dependencies_recurrence() -> None:
    walk = Scan(init={"x": "start"}, step={"x": prev("x") + 1.0}, output="x")
    assert find_dependencies(Model({"start": Uniform(), "w": walk}).graph)["w"] == ["start"]


def test_find_dependencies_read_twice() -> None:
    law = Normal(mean="a")
    model = Model({"a": Uniform(), "y": law + law})
    assert find_dependencies(model.graph)["y"] == ["a"]


####################################
#     Tests for describe_model     #
####################################


def test_describe_model() -> None:
    model = Model(
        {"x": Uniform(axes="time"), "y": Normal(mean="x", std=1.0)},
        outputs=["y"],
        roles={"y": "target"},
    )
    assert describe_model(model).split("\n") == [
        "name  kind   shape  axes  categories  random  shared  role    output  reads",
        "x     float  ()     time  -           yes     no      latent  no      -",
        "y     float  ()     time  -           yes     no      target  yes     x",
    ]
