from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.timeseries import time_series_anomalies
from startorch.datasets.timeseries.anomalies import AnomalyLabels, InjectAnomalies

###################################
#     Tests for AnomalyLabels     #
###################################


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (0, [0, 0, 0, 0, 0]),
        (1, [0, 0, 1, 0, 0]),
        (2, [0, 0, 2, 2, 2]),
        (3, [0, 0, 3, 3, 3]),
        (4, [0, 0, 4, 4, 0]),
    ],
)
def test_anomaly_labels_apply(kind: int, expected: list) -> None:
    labels = AnomalyLabels(duration=2).apply(
        torch.zeros(1, 5), torch.full((1, 5), kind), torch.full((1, 5), 0.5)
    )
    assert labels.tolist() == [expected]


def test_anomaly_labels_empty() -> None:
    op = AnomalyLabels(duration=2)
    assert op.apply(torch.zeros(2, 0), torch.zeros(2, 0), torch.zeros(2, 0)).shape == (2, 0)


def test_anomaly_labels_infer() -> None:
    assert AnomalyLabels(duration=2).infer(Var("float"), Var("int"), Var("float")) == Var(
        "int", categories=5
    )


def test_anomaly_labels_axis() -> None:
    assert AnomalyLabels(duration=2).axis == "time"


#####################################
#     Tests for InjectAnomalies     #
#####################################


@pytest.mark.parametrize(
    ("labels", "side", "expected"),
    [
        ([0, 0, 0, 0], 0.9, [1.0, 2.0, 3.0, 4.0]),
        ([0, 1, 0, 0], 0.9, [1.0, 7.0, 3.0, 4.0]),
        ([0, 2, 2, 2], 0.1, [1.0, -3.0, -2.0, -1.0]),
        ([0, 3, 3, 3], 0.9, [1.0, 4.5, 8.0, 11.5]),
        ([0, 4, 4, 0], 0.9, [1.0, 2.0, 2.0, 4.0]),
    ],
    ids=["normal", "spike", "shift", "drift", "stuck"],
)
def test_inject_anomalies_apply(labels: list, side: float, expected: list) -> None:
    op = InjectAnomalies(magnitude=5.0, duration=2)
    output = op.apply(
        torch.tensor([[1.0, 2.0, 3.0, 4.0]]), torch.tensor([labels]), torch.full((1, 4), side)
    )
    assert output.tolist() == [expected]


def test_inject_anomalies_empty() -> None:
    op = InjectAnomalies(magnitude=5.0, duration=2)
    assert op.apply(torch.zeros(2, 0), torch.zeros(2, 0), torch.zeros(2, 0)).shape == (2, 0)


def test_inject_anomalies_infer() -> None:
    op = InjectAnomalies(magnitude=5.0, duration=2)
    assert op.infer(Var("float"), Var("int"), Var("float")) == Var("float")


def test_inject_anomalies_axis() -> None:
    assert InjectAnomalies(magnitude=5.0, duration=2).axis == "time"


#########################################
#     Tests for time_series_anomalies     #
#########################################


def sample(**kwargs: object) -> dict:
    return time_series_anomalies(**kwargs).sample(1000, sizes={"time": 30}, rng=1, keep="all")


def test_time_series_anomalies_without_anomaly() -> None:
    batch = sample(rate=0.0)
    assert objects_are_equal(batch["value"], batch["clean"])


def test_time_series_anomalies_all_kinds() -> None:
    assert sample(rate=1.0)["target"].unique().tolist() == [0, 1, 2, 3, 4]


def test_time_series_anomalies_one_kind_per_series() -> None:
    labels = sample(rate=1.0)["target"]
    assert ((labels == 0) | (labels == labels.amax(dim=1, keepdim=True))).all()


def test_time_series_anomalies_normal_steps_are_clean() -> None:
    batch = sample()
    normal = batch["target"] == 0
    assert objects_are_equal(batch["value"][normal], batch["clean"][normal])


def test_time_series_anomalies_rate() -> None:
    anomalous = sample(rate=0.3)["target"].amax(dim=1) > 0
    assert anomalous.float().mean().item() == pytest.approx(0.3, abs=0.05)


@pytest.mark.parametrize(
    ("name", "value"),
    [("rate", 1.5), ("magnitude", -1.0), ("duration", 0), ("coefficient", 2.0)],
)
def test_time_series_anomalies_incorrect_argument(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        time_series_anomalies(**{name: value})
