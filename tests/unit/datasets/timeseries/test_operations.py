from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.datasets.timeseries import Inventory, Queue

###########################
#     Tests for Queue     #
###########################


def test_queue_lindley_recursion() -> None:
    batch = Queue().sample(3, sizes={"time": 50}, rng=1)
    waiting = batch["waiting_time"]
    expected = (
        waiting[:, :-1] + batch["service_time"][:, :-1] - batch["inter_arrival_time"][:, 1:]
    ).clamp(min=0.0)
    assert objects_are_allclose(waiting[:, 1:], expected)


def test_queue_first_customer_does_not_wait() -> None:
    batch = Queue().sample(5, sizes={"time": 1}, rng=1)
    assert objects_are_allclose(batch["waiting_time"], torch.zeros(5, 1))


def test_queue_mean_waiting_time() -> None:
    batch = Queue(arrival_rate=0.5, service_rate=1.0).sample(4000, sizes={"time": 100}, rng=1)
    # rate / (service_rate * (service_rate - rate))
    assert batch["waiting_time"][:, -1].mean().item() == pytest.approx(1.0, abs=0.1)


@pytest.mark.parametrize("name", ["arrival_rate", "service_rate"])
def test_queue_incorrect_rate(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        Queue(**{name: 0.0})


###############################
#     Tests for Inventory     #
###############################


def test_inventory_policy() -> None:
    dataset = Inventory(reorder_point=2, order_up_to=10, demand_rate=4.0, lead_time=2)
    batch = dataset.sample(3, sizes={"time": 30}, rng=1)
    demand, stock, order = batch["demand"].tolist(), batch["stock"], batch["order"]
    expected_stock, expected_order = [], []
    for row in demand:
        level, orders, stocks = 10.0, [0.0, 0.0], []
        for value in row:
            arrival = orders[-2]
            level = max(level + arrival - value, 0.0)
            position = level + orders[-1]
            orders.append(10.0 - position if position <= 2 else 0.0)
            stocks.append(level)
        expected_stock.append(stocks)
        expected_order.append(orders[2:])
    assert objects_are_allclose(
        [stock, order], [torch.tensor(expected_stock), torch.tensor(expected_order)]
    )


def test_inventory_first_step() -> None:
    batch = Inventory(reorder_point=0, order_up_to=1000, lead_time=1).sample(
        2, sizes={"time": 1}, rng=1
    )
    assert objects_are_allclose(batch["stock"], 1000.0 - batch["demand"])


@pytest.mark.parametrize(
    ("name", "value"),
    [("reorder_point", -1), ("order_up_to", 20), ("lead_time", 0), ("demand_rate", 0.0)],
)
def test_inventory_incorrect_argument(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        Inventory(**{name: value})
