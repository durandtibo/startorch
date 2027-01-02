r"""Contain the benchmark suite: fixed tasks, splits, shifts of several
severities and the score of an oracle."""

from __future__ import annotations

__all__ = ["BenchmarkTask", "benchmark_suite"]

from dataclasses import dataclass
from typing import TYPE_CHECKING

from coola.validation import validate_int, validate_range

from startorch.data.dataset import Dataset
from startorch.datasets.tabular import (
    blobs_classification,
    friedman1_regression,
    linear_regression,
)
from startorch.queries import bayes_accuracy, oracle_log_score

if TYPE_CHECKING:
    from collections.abc import Callable

    from startorch.core.model import Model

# the number of examples of each split
_SPLITS = {"train": 10_000, "validation": 2_000, "test": 2_000}
_SEED = 1
_METRICS = {"accuracy": bayes_accuracy, "log_score": oracle_log_score}


@dataclass(frozen=True)
class BenchmarkTask:
    r"""Implement a task of the benchmark suite.

    The severity 0 is the task without shift. A higher severity makes the
    targets harder to predict, to measure how a learner trained at the
    severity 0 behaves under a shift.

    Args:
        name: The name of the task.
        metric: ``'accuracy'``, higher is better, or ``'log_score'``, the
            mean of minus the log density of the targets, lower is
            better.
        factory: The function that makes the model of a shift.
        shifts: The argument of ``factory`` of each severity.

    Example usage:

    ```pycon

    >>> from startorch.data import benchmark_suite
    >>> task = benchmark_suite()["linear_regression"]
    >>> len(task.dataset("test", severity=2))
    2000
    >>> task.oracle_score(num_examples=1000) < task.oracle_score(3, num_examples=1000)
    True

    ```
    """

    name: str
    metric: str
    factory: Callable[[float], Model]
    shifts: tuple[float, ...]

    def model(self, severity: int = 0) -> Model:
        r"""Make the model of a severity.

        Args:
            severity: The severity of the shift, from 0.

        Returns:
            The model.

        Raises:
            TypeError: if ``severity`` is not an integer.
            ValueError: if ``severity`` is not in
                ``[0, len(shifts) - 1]``.

        Example usage:

        ```pycon

        >>> from startorch.data import benchmark_suite
        >>> benchmark_suite()["blobs"].model(1).sample(2, rng=1)["feature"].shape
        torch.Size([2, 2])

        ```
        """
        validate_int(severity, name="severity")
        validate_range(severity, 0, len(self.shifts) - 1, name="severity")
        return self.factory(self.shifts[severity])

    def dataset(self, split: str = "train", *, severity: int = 0) -> Dataset:
        r"""Make the dataset of a split, which is the same at each call.

        Args:
            split: ``'train'``, ``'validation'`` or ``'test'``, of 10,000,
                2,000 and 2,000 examples.
            severity: The severity of the shift, from 0.

        Returns:
            The dataset.

        Raises:
            TypeError: if ``severity`` is not an integer.
            ValueError: if ``split`` is unknown or ``severity`` is not
                valid.

        Example usage:

        ```pycon

        >>> from startorch.data import benchmark_suite
        >>> len(benchmark_suite()["friedman1"].dataset("validation"))
        2000

        ```
        """
        if split not in _SPLITS:
            msg = f"`split` has to be one of {tuple(_SPLITS)} (received {split!r})"
            raise ValueError(msg)
        return Dataset(self.model(severity), _SPLITS[split], seed=_SEED, split=split)

    def oracle_score(self, severity: int = 0, *, num_examples: int = 10_000) -> float:
        r"""Estimate the score of an oracle, the best score on average.

        The accuracy oracle reads the inputs only, see
        ``queries.bayes_accuracy``, and the log score oracle also knows
        the latent values, see ``queries.oracle_log_score``.

        Args:
            severity: The severity of the shift, from 0.
            num_examples: The number of sampled examples, at least 1.

        Returns:
            The score, which is the same at each call.

        Raises:
            TypeError: if an argument is not an integer.
            ValueError: if ``severity`` or ``num_examples`` is not valid.

        Example usage:

        ```pycon

        >>> from startorch.data import benchmark_suite
        >>> benchmark_suite()["blobs"].oracle_score(num_examples=100) > 0.8
        True

        ```
        """
        return _METRICS[self.metric](self.model(severity), num_examples=num_examples, rng=_SEED)


def benchmark_suite() -> dict[str, BenchmarkTask]:
    r"""Get the tasks of the benchmark suite, by name.

    The shifts are the standard deviation of the noise of the regression
    tasks and of the clusters of the classification task.

    Returns:
        The tasks.

    Example usage:

    ```pycon

    >>> from startorch.data import benchmark_suite
    >>> sorted(benchmark_suite())
    ['blobs', 'friedman1', 'linear_regression']

    ```
    """
    tasks = [
        BenchmarkTask(
            name="linear_regression",
            metric="log_score",
            factory=_linear_regression,
            shifts=(0.5, 1.0, 2.0, 4.0),
        ),
        BenchmarkTask(
            name="friedman1",
            metric="log_score",
            factory=_friedman1,
            shifts=(1.0, 2.0, 4.0, 8.0),
        ),
        BenchmarkTask(
            name="blobs",
            metric="accuracy",
            factory=_blobs,
            shifts=(1.0, 1.5, 2.0, 3.0),
        ),
    ]
    return {task.name: task for task in tasks}


def _linear_regression(noise_std: float) -> Model:
    r"""Make the linear regression task.

    Args:
        noise_std: The standard deviation of the noise.

    Returns:
        The model.
    """
    return linear_regression(weights=[1.0, -2.0, 0.5, 0.0, 0.0], noise_std=noise_std)


def _friedman1(noise_std: float) -> Model:
    r"""Make the Friedman 1 regression task.

    Args:
        noise_std: The standard deviation of the noise.

    Returns:
        The model.
    """
    return friedman1_regression(noise_std=noise_std)


def _blobs(cluster_std: float) -> Model:
    r"""Make the classification task of three clusters.

    Args:
        cluster_std: The standard deviation of the clusters.

    Returns:
        The model.
    """
    return blobs_classification([[-2.0, 0.0], [2.0, 0.0], [0.0, 3.0]], cluster_std=cluster_std)
