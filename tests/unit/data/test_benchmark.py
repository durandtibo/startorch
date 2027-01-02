from __future__ import annotations

import pytest
from coola.equality import objects_are_equal

from startorch.core import Model
from startorch.data import BenchmarkTask, benchmark_suite
from startorch.data.benchmark import _blobs, _friedman1, _linear_regression

NAMES = ["linear_regression", "friedman1", "blobs"]

###################################
#     Tests for BenchmarkTask     #
###################################


def task() -> BenchmarkTask:
    return benchmark_suite()["linear_regression"]


@pytest.mark.parametrize("severity", [-1, 4])
def test_benchmark_task_model_incorrect_severity(severity: int) -> None:
    with pytest.raises(ValueError, match=r"severity"):
        task().model(severity)


@pytest.mark.parametrize(
    ("split", "size"), [("train", 10000), ("validation", 2000), ("test", 2000)]
)
def test_benchmark_task_dataset_size(split: str, size: int) -> None:
    assert len(task().dataset(split)) == size


def test_benchmark_task_dataset_is_fixed() -> None:
    assert objects_are_equal(task().dataset("test")[3], task().dataset("test")[3])


def test_benchmark_task_dataset_unknown_split() -> None:
    with pytest.raises(ValueError, match=r"`split` has to be one of"):
        task().dataset("other")


def test_benchmark_task_oracle_score_is_fixed() -> None:
    assert task().oracle_score(num_examples=50) == task().oracle_score(num_examples=50)


#####################################
#     Tests for benchmark_suite     #
#####################################


def test_benchmark_suite_names() -> None:
    assert list(benchmark_suite()) == NAMES


@pytest.mark.parametrize("name", NAMES)
def test_benchmark_suite_shifts_are_harder(name: str) -> None:
    current = benchmark_suite()[name]
    scores = [current.oracle_score(severity, num_examples=2000) for severity in range(4)]
    assert scores == sorted(scores, reverse=current.metric == "accuracy")


########################################
#     Tests for _linear_regression     #
########################################


def test_linear_regression() -> None:
    assert isinstance(_linear_regression(1.0), Model)


################################
#     Tests for _friedman1     #
################################


def test_friedman1() -> None:
    assert isinstance(_friedman1(1.0), Model)


############################
#     Tests for _blobs     #
############################


def test_blobs() -> None:
    assert _blobs(1.0).sample(2, rng=1)["feature"].shape == (2, 2)
