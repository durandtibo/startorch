from __future__ import annotations

import json

import pytest

from startorch.core import Model, Var
from startorch.datasets.cards import _format_row, dataset_card
from startorch.datasets.tabular import checkerboard_classification
from startorch.laws import Normal

##################################
#     Tests for dataset_card     #
##################################


def test_dataset_card() -> None:
    model = Model({"x": Normal()})
    assert dataset_card(model) == "\n".join(
        [
            "# Model",
            "",
            "## Variables",
            "",
            "| Name | Kind | Shape of one example | Categories |",
            "|---|---|---|---|",
            "| `x` | float | () | - |",
            "",
            "## Configuration",
            "",
            "```json",
            json.dumps(model.to_config(), indent=2),
            "```",
            "",
        ]
    )


def test_dataset_card_recipe_title() -> None:
    assert dataset_card(checkerboard_classification()).startswith("# checkerboard_classification\n")


def test_dataset_card_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"dataset"):
        dataset_card("data")


#################################
#     Tests for _format_row     #
#################################


@pytest.mark.parametrize(
    ("var", "row"),
    [
        (Var("float"), "| `x` | float | () | - |"),
        (Var("float", (3,)), "| `x` | float | (3,) | - |"),
        (Var("int", (), axes="time", categories=4), "| `x` | int | (time,) | 4 |"),
        (Var("bool", (2, 3), axes="time"), "| `x` | bool | (time, 2, 3) | - |"),
    ],
)
def test_format_row(var: Var, row: str) -> None:
    assert _format_row("x", var) == row
