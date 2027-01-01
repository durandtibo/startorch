r"""Contain the Bayes-optimal accuracy of the classification datasets."""

from __future__ import annotations

__all__ = ["bayes_accuracy"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge, validate_int

from startorch import constants as ct
from startorch.datasets.tabular.classification import (
    BlobsClassification,
    Classification,
    HypercubeClassification,
    MultiLabel,
)

if TYPE_CHECKING:
    from startorch.core.model import Model


def bayes_accuracy(
    dataset: Model, *, num_examples: int = 10000, rng: torch.Generator | int | None = None
) -> float:
    r"""Estimate the best accuracy that a classifier can have on a
    dataset, from the exact probabilities of the classes.

    It is the mean, over sampled features, of the probability of the most
    likely class. For ``MultiLabel`` it is the accuracy averaged over the
    labels.

    Args:
        dataset: A ``Classification``, ``BlobsClassification``,
            ``HypercubeClassification`` or ``MultiLabel`` dataset.
        num_examples: The number of sampled examples, at least 1.
        rng: The source of randomness, see ``Model.sample``.

    Returns:
        The accuracy.

    Raises:
        TypeError: if the probabilities of the dataset are not known, as
            for a model made with ``update`` or ``do``, or
            ``num_examples`` is not an integer.
        ValueError: if ``num_examples`` is lower than 1.

    Example usage:

    ```pycon

    >>> from startorch.datasets.bayes import bayes_accuracy
    >>> from startorch.datasets.tabular import BlobsClassification
    >>> bayes_accuracy(BlobsClassification([[0.0], [20.0]]), num_examples=100, rng=1)
    1.0

    ```
    """
    supported = (BlobsClassification, Classification, HypercubeClassification, MultiLabel)
    if not isinstance(dataset, supported):
        msg = (
            f"The probabilities of the classes of {type(dataset).__qualname__} are not known "
            f"(supported: {', '.join(cls.__name__ for cls in supported)})"
        )
        raise TypeError(msg)
    validate_int(num_examples, name="num_examples")
    validate_ge(num_examples, 1, name="num_examples")
    feature = dataset.sample(num_examples, rng=rng)[ct.FEATURE]
    probabilities = dataset.class_probabilities(feature)
    if isinstance(dataset, MultiLabel):
        best = torch.maximum(probabilities, 1 - probabilities)
    else:
        best = probabilities.max(dim=1).values
    return best.mean().item()
