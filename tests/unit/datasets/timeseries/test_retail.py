from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.datasets.timeseries import retail_demand
from startorch.datasets.timeseries.retail import category_values

#####################################
#     Tests for category_values     #
#####################################


def test_category_values() -> None:
    values = category_values.apply(torch.tensor([[1, 0]]), torch.tensor([[5.0, 7.0]]))
    assert values.tolist() == [[7.0, 5.0]]


###################################
#     Tests for retail_demand     #
###################################


def test_retail_demand_sales_are_at_most_the_demand() -> None:
    batch = retail_demand().sample(4, sizes={"time": 30}, rng=1, keep="all")
    assert torch.all(batch["target"] <= batch["demand"])


def test_retail_demand_stockout_sales_are_the_stock() -> None:
    batch = retail_demand(stock_cover=0.5).sample(4, sizes={"time": 30}, rng=1, keep="all")
    assert objects_are_equal(batch["target"][batch["stockout"]], batch["stock"][batch["stockout"]])


def test_retail_demand_without_promotion() -> None:
    batch = retail_demand(promotion_prob=0.0).sample(2, sizes={"time": 5}, rng=1)
    assert objects_are_equal(batch["price"], torch.ones(2, 5, 20))


def test_retail_demand_weekday() -> None:
    batch = retail_demand().sample(1, sizes={"time": 9}, rng=1)
    assert batch["weekday"].flatten().tolist() == [0, 1, 2, 3, 4, 5, 6, 0, 1]


def test_retail_demand_items_are_shared_by_the_stores() -> None:
    elasticity = retail_demand().sample(3, sizes={"time": 2}, rng=1)["elasticity"]
    assert objects_are_equal(elasticity, elasticity[:1].expand_as(elasticity).clone())


def test_retail_demand_promotions_raise_the_demand() -> None:
    batch = retail_demand(promotion_prob=0.5, stock_cover=100.0).sample(
        64, sizes={"time": 30}, rng=1
    )
    sales, promoted = batch["target"].double(), batch["price"] < 1
    assert sales[promoted].mean().item() > 1.3 * sales[~promoted].mean().item()


@pytest.mark.parametrize(
    "name",
    ["num_items", "num_categories", "promotion_prob", "seasonality", "store_std", "stock_cover"],
)
def test_retail_demand_incorrect(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        retail_demand(**{name: -1})
