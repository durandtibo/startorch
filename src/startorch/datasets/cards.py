r"""Contain the dataset cards."""

from __future__ import annotations

__all__ = ["dataset_card"]

import json
from typing import TYPE_CHECKING

from coola.validation import validate_isinstance

from startorch.core.model import Model

if TYPE_CHECKING:
    from startorch.core.var import Var


def dataset_card(dataset: Model) -> str:
    r"""Make the card of a dataset, a description in Markdown of its
    variables and of its configuration.

    The configuration is enough to build the dataset again with
    ``Model.from_config``. The values of its tensors are written in
    full, so the card of a dataset with large tables is long.

    Args:
        dataset: The dataset, or any model.

    Returns:
        The card.

    Raises:
        TypeError: if ``dataset`` is not a model.

    Example usage:

    ```pycon

    >>> from startorch.datasets.cards import dataset_card
    >>> from startorch.datasets.tabular import CheckerboardClassification
    >>> print(dataset_card(CheckerboardClassification()))
    # CheckerboardClassification
    <BLANKLINE>
    ## Variables
    <BLANKLINE>
    | Name | Kind | Shape of one example | Categories |
    |---|---|---|---|
    | `target` | int | () | - |
    | `feature` | float | (2,) | - |
    <BLANKLINE>
    ## Configuration
    <BLANKLINE>
    ```json
    {
      "_target_": "startorch.datasets.tabular.CheckerboardClassification",
      "num_squares": 4,
      "noise_std": 0.0
    }
    ```
    <BLANKLINE>

    ```
    """
    validate_isinstance(dataset, Model, name="dataset")
    lines = [
        f"# {type(dataset).__qualname__}",
        "",
        "## Variables",
        "",
        "| Name | Kind | Shape of one example | Categories |",
        "|---|---|---|---|",
        *(_format_row(name, var) for name, var in dataset.schema.items()),
        "",
        "## Configuration",
        "",
        "```json",
        json.dumps(dataset.to_config(), indent=2),
        "```",
        "",
    ]
    return "\n".join(lines)


def _format_row(name: str, var: Var) -> str:
    r"""Format the row of a variable in the table of a card.

    Args:
        name: The name of the variable.
        var: The description of its values.

    Returns:
        The row in Markdown.
    """
    shape = [str(size) for size in var.shape]
    if var.time:
        shape = ["length", *shape]
    text = f"({shape[0]},)" if len(shape) == 1 else f"({', '.join(shape)})"
    categories = "-" if var.categories is None else var.categories
    return f"| `{name}` | {var.kind} | {text} | {categories} |"
