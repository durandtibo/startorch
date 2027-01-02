from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import Model, laws, ops, shared
from startorch.core.expr import make_context
from startorch.laws import Normal
from startorch.queries.values import (
    _as_kind,
    _check_mask,
    _join_unshared_tasks,
    is_shared_only,
    join_tasks,
    read_values,
    split_tasks,
    split_values,
)

if TYPE_CHECKING:
    from startorch.core.model import ModelGraph

#################################
#     Tests for read_values     #
#################################


def test_read_values() -> None:
    mask = torch.tensor([[True, False]])
    given, context = read_values(
        Model({"x": laws.Normal(axes="time")}).graph, {"x": torch.zeros(1, 2), "time_mask": mask}
    )
    assert list(given) == ["x"]
    assert objects_are_equal(context.masks, {"time": mask})


def test_read_values_unknown_name() -> None:
    with pytest.raises(ValueError, match=r"Unknown variables: \['y'\]"):
        read_values(Model({"x": laws.Normal()}).graph, {"y": torch.zeros(1)})


##################################
#     Tests for split_values     #
##################################


def test_split_values() -> None:
    model = Model(
        {
            "a": laws.Normal(shape=(2,)),
            "b": laws.Integer(0, 3, shape=(1,)),
            "c": ops.Concat()("a", "b"),
        }
    )
    values = split_values(model.graph, {"c": torch.tensor([[1.0, 2.0, 1.0]])})
    assert objects_are_equal(
        values,
        {
            "c": torch.tensor([[1.0, 2.0, 1.0]]),
            "a": torch.tensor([[1.0, 2.0]]),
            "b": torch.tensor([[1]]),
        },
    )


def test_split_values_keeps_given_values() -> None:
    model = Model({"a": laws.Normal(shape=(1,)), "c": ops.Concat()("a", "a")})
    values = split_values(model.graph, {"a": torch.zeros(1, 1), "c": torch.ones(1, 2)})
    assert values["a"].tolist() == [[0.0]]


def test_split_values_unnamed_input() -> None:
    model = Model(
        {"c": ops.Concat()(laws.Normal(shape=(1,)), laws.Normal(shape=(1,)))},
    )
    assert list(split_values(model.graph, {"c": torch.ones(1, 2)})) == ["c"]


##############################
#     Tests for _as_kind     #
##############################


@pytest.mark.parametrize(
    ("value", "kind", "expected"),
    [
        (torch.tensor([1.0]), "int", torch.tensor([1])),
        (torch.tensor([1]), "float", torch.tensor([1.0])),
        (torch.tensor([1.0]), "bool", torch.tensor([True])),
        (
            torch.tensor([1.0], dtype=torch.float64),
            "float",
            torch.tensor([1.0], dtype=torch.float64),
        ),
    ],
)
def test_as_kind(value: torch.Tensor, kind: str, expected: torch.Tensor) -> None:
    assert objects_are_equal(_as_kind(value, kind), expected)


#################################
#     Tests for _check_mask     #
#################################


def test_check_mask_valid() -> None:
    context = make_context(2, sizes={"time": 3}, rng=1, device="cpu")
    _check_mask(torch.ones(2, 3, dtype=torch.bool), "time", context)


def test_check_mask_not_boolean() -> None:
    context = make_context(2, sizes={"time": 3}, rng=1, device="cpu")
    with pytest.raises(TypeError, match=r"'time_mask' has to be boolean"):
        _check_mask(torch.ones(2, 3), "time", context)


def test_check_mask_of_another_axis() -> None:
    context = make_context(2, sizes={"node": 3}, rng=1, device="cpu")
    _check_mask(torch.ones(2, 3, dtype=torch.bool), "node", context)


def test_check_mask_incorrect_shape() -> None:
    context = make_context(2, sizes={"time": 3}, rng=1, device="cpu")
    with pytest.raises(ValueError, match=r"has to have the shape"):
        _check_mask(torch.ones(3, 2, dtype=torch.bool), "time", context)


################################
#     Tests for join_tasks     #
################################


def shared_graph() -> ModelGraph:
    return Model({"w": shared(Normal()), "y": Normal(mean="w")}).graph


def test_join_tasks() -> None:
    values, num_tasks = join_tasks(
        shared_graph(), {"w": torch.tensor([1.0, 2.0]), "y": torch.zeros(2, 3)}
    )
    assert (values["w"].tolist(), values["y"].shape, num_tasks) == (
        [1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
        (6,),
        2,
    )


def test_join_tasks_one_task() -> None:
    values, num_tasks = join_tasks(shared_graph(), {"w": torch.tensor(1.0), "y": torch.zeros(2)})
    assert (values["w"].tolist(), num_tasks) == ([1.0, 1.0], None)


@pytest.mark.parametrize("values", [{"y": torch.zeros(2)}, 1])
def test_join_tasks_without_shared_value(values: object) -> None:
    assert join_tasks(shared_graph(), values) == (values, None)


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ({"w": torch.zeros(2, 2), "y": torch.zeros(2, 3)}, r"has the shape"),
        ({"w": torch.zeros(2)}, r"same numbers of tasks"),
        ({"w": torch.zeros(3), "y": torch.zeros(2, 3)}, r"do not start with"),
    ],
)
def test_join_tasks_invalid(values: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        join_tasks(shared_graph(), values)


#################################
#     Tests for split_tasks     #
#################################


def test_split_tasks() -> None:
    assert split_tasks(torch.zeros(5, 6), 2, dim=1).shape == (5, 2, 3)


def test_split_tasks_none() -> None:
    value = torch.zeros(3)
    assert split_tasks(value, None) is value


def test_join_tasks_shared_only_without_tasks() -> None:
    values, num_tasks = join_tasks(Model({"w": shared(Normal())}).graph, {"w": torch.tensor(1.0)})
    assert objects_are_equal((values, num_tasks), ({"w": torch.tensor([1.0])}, None))


def test_join_tasks_shared_only_with_tasks() -> None:
    values, num_tasks = join_tasks(
        Model({"w": shared(Normal())}).graph, {"w": torch.tensor([1.0, 2.0])}
    )
    assert objects_are_equal((values, num_tasks), ({"w": torch.tensor([1.0, 2.0])}, 2))


def test_join_tasks_shared_only_ignores_masks() -> None:
    graph = Model({"w": shared(Normal(axes="time"))}).graph
    values, _ = join_tasks(
        graph, {"w": torch.zeros(3), "time_mask": torch.ones(4, 3, dtype=torch.bool)}
    )
    assert objects_are_equal(values, {"w": torch.zeros(1, 3)})


####################################
#     Tests for is_shared_only     #
####################################


def test_is_shared_only() -> None:
    assert is_shared_only(Model({"w": shared(Normal())}).graph)


def test_is_shared_only_with_value_of_examples() -> None:
    assert not is_shared_only(shared_graph())


##########################################
#     Tests for _join_unshared_tasks     #
##########################################


def test_join_unshared_tasks() -> None:
    graph = Model({"x": Normal(), "y": Normal(axes="time")}).graph
    values, num_tasks = _join_unshared_tasks(
        graph,
        {
            "x": torch.tensor([[1.0], [2.0]]),
            "y": torch.zeros(2, 1, 4),
            "time_mask": torch.ones(2, 1, 4, dtype=torch.bool),
        },
    )
    assert objects_are_equal(
        (values, num_tasks),
        (
            {
                "x": torch.tensor([1.0, 2.0]),
                "y": torch.zeros(2, 4),
                "time_mask": torch.ones(2, 4, dtype=torch.bool),
            },
            2,
        ),
    )


@pytest.mark.parametrize(
    "values",
    [
        {"x": torch.zeros(2)},
        {"x": torch.zeros(2, 3), "y": torch.zeros(2)},
        {"x": 1.0},
        {"z": torch.zeros(2, 3)},
        {},
    ],
)
def test_join_unshared_tasks_without_tasks(values: dict) -> None:
    graph = Model({"x": Normal(), "y": Normal()}).graph
    assert _join_unshared_tasks(graph, values) == (values, None)


def test_join_unshared_tasks_different_numbers() -> None:
    graph = Model({"x": Normal(), "y": Normal()}).graph
    with pytest.raises(ValueError, match=r"same numbers of tasks and of examples"):
        _join_unshared_tasks(graph, {"x": torch.zeros(2, 3), "y": torch.zeros(3, 3)})
