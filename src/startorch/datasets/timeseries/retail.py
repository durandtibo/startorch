r"""Contain the sales of the items of stores, with their true price
elasticity."""

from __future__ import annotations

__all__ = ["category_values", "retail_demand"]

import math

import torch
from coola.validation import (
    validate_finite,
    validate_ge,
    validate_gt,
    validate_int,
    validate_number,
    validate_range,
)

from startorch import constants as ct
from startorch.core import Constant, Ref
from startorch.core.expr import shared
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.laws import Bernoulli, Integer, Normal, Poisson, Uniform
from startorch.ops import Cast, Clamp, Cumsum, Exp, Fmod, Log, Sin


def _infer_category_values(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``category_values``.

    Returns:
        The description of the values.
    """
    return Var("float", variables[0].shape)


@op(infer=_infer_category_values)
def category_values(category: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    r"""Give each item the value of its category.

    Args:
        category: The category of each item, of shape
            ``(num_examples, num_items)``.
        values: The value of each category, of shape
            ``(num_examples, num_categories)``.

    Returns:
        The values, of shape ``(num_examples, num_items)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.timeseries.retail import category_values
    >>> category_values.apply(torch.tensor([[1, 0, 1]]), torch.tensor([[5.0, 7.0]]))
    tensor([[7., 5., 7.]])

    ```
    """
    return values.gather(1, category)


@recipe(difficulty=("promotion_prob", "stock_cover"), budget_ms=150.0, defaults={"time": 100})
def retail_demand(
    *,
    num_items: int = 20,
    num_categories: int = 4,
    promotion_prob: float = 0.15,
    seasonality: float = 0.3,
    store_std: float = 0.3,
    stock_cover: float = 1.5,
) -> Model:
    r"""Implement the daily sales of the items of a catalogue in stores,
    with promotions, a weekly calendar and stock-outs.

    Each example is a store. The items, their categories, their base
    demand, their weekly pattern and their price elasticity are shared by
    the stores of a task. The demand of an item in a day is Poisson, with
    a logarithm that is the sum of the base demand of the item, the
    effect of its category and of the store, a weekly pattern and
    ``elasticity * log(price)``, where the price is 1 without promotion.
    The sales are the demand, up to the stock of the day.

    The batch has the keys ``'target'``, the sales, ``'price'`` and
    ``'stockout'``, of shape ``(num_examples, time, num_items)``,
    ``'category'`` and ``'elasticity'``, of shape
    ``(num_examples, num_items)``, and ``'weekday'``, of shape
    ``(num_examples, time, 1)``. ``do(price=...)`` gives the
    counterfactual sales.

    Difficulty: ``promotion_prob``, as rare promotions say less on the
    elasticity, and ``stock_cover``, as low stocks hide the demand.

    Args:
        num_items: The number of items, at least 1.
        num_categories: The number of categories, at least 1.
        promotion_prob: The probability of a promotion of an item in a
            day, in ``[0, 1]``.
        seasonality: The amplitude of the weekly pattern of the
            logarithm of the demand, non-negative.
        store_std: The standard deviation of the effect of a store,
            non-negative.
        stock_cover: The mean stock of a day divided by the base demand,
            greater than 0.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.timeseries import retail_demand
    >>> batch = retail_demand(num_items=5).sample(3, sizes={"time": 14}, rng=1)
    >>> batch["target"].shape, batch["elasticity"].shape
    (torch.Size([3, 14, 5]), torch.Size([3, 5]))

    ```
    """
    for name, value in (("num_items", num_items), ("num_categories", num_categories)):
        validate_int(value, name=name)
        validate_ge(value, 1, name=name)
    validate_number(promotion_prob, name="promotion_prob")
    validate_range(promotion_prob, 0.0, 1.0, name="promotion_prob")
    for name, value in (("seasonality", seasonality), ("store_std", store_std)):
        validate_finite(value, name=name)
        validate_ge(value, 0, name=name)
    validate_finite(stock_cover, name="stock_cover")
    validate_gt(stock_cover, 0, name="stock_cover")
    items = (int(num_items),)
    # the index of the day, from 0, broadcast over the items
    day = Cumsum()(Constant(torch.ones(1, dtype=torch.long, device="cpu"), axes="time")) - 1
    variables = {
        "item_category": shared(Integer(0, int(num_categories), shape=items)),
        "category_effect": shared(Normal(std=0.5, shape=(int(num_categories),))),
        "base": shared(Normal(mean=2.0, std=0.5, shape=items)),
        "phase": shared(Uniform(0.0, 2.0 * math.pi, shape=items)),
        "item_elasticity": shared(Uniform(-3.0, -0.5, shape=items)),
        "store": Normal(shape=(1,)) * float(store_std),
        "day": day,
        "weekday": Fmod()("day", 7),
        "promotion": Bernoulli(float(promotion_prob), shape=items, axes="time"),
        "discount": Uniform(0.1, 0.4, shape=items, axes="time"),
        "price": 1.0 - Cast("float")("promotion") * Ref("discount"),
        "level": Ref("base") + category_values("item_category", "category_effect") + Ref("store"),
        "demand": Poisson(
            Exp()(
                Ref("level")
                + float(seasonality)
                * Sin()(Cast("float")("weekday") * (2.0 * math.pi / 7.0) + Ref("phase"))
                + Ref("item_elasticity") * Log()("price")
            ),
        ),
        "stock": Poisson(float(stock_cover) * Exp()("level"), axes="time"),
        "stockout": Cast("bool")(Ref("stock") < Ref("demand")),
        ct.TARGET: Ref("demand") - Clamp(min_value=0)(Ref("demand") - Ref("stock")),
        # the shared values of each store
        "category": Ref("item_category") + Cast("long")(Ref("store") * 0.0),
        "elasticity": Ref("item_elasticity") + Ref("store") * 0.0,
    }
    return Model(
        variables,
        outputs=[ct.TARGET, "price", "stockout", "weekday", "category", "elasticity"],
        roles={
            "target": "target",
            "price": "input",
            "stockout": "input",
            "weekday": "input",
            "category": "input",
            "elasticity": "latent",
        },
    )
