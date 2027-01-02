r"""Contain the Bayes-optimal accuracy of a classification model."""

from __future__ import annotations

__all__ = ["bayes_accuracy"]

from typing import TYPE_CHECKING

from coola.validation import validate_ge, validate_int

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from startorch.core.model import Model


def bayes_accuracy(
    model: Model,
    target: str,
    *,
    observed: Sequence[str],
    num_examples: int = 10000,
    rng: torch.Generator | int | None = None,
) -> float:
    r"""Estimate the best accuracy that a classifier of a variable can
    have from the values of other variables.

    It is the mean, over sampled examples, of the probability of the most
    likely category, see ``Model.posterior``. For a target with several
    components, such as several labels, it is the accuracy averaged over
    the components.

    Args:
        model: The model.
        target: The name of the variable to predict, with categories.
        observed: The names of the variables that the classifier reads.
        num_examples: The number of sampled examples, at least 1.
        rng: The source of randomness, see ``Model.sample``.

    Returns:
        The accuracy.

    Raises:
        TypeError: if ``num_examples`` is not an integer.
        ValueError: if ``num_examples`` is lower than 1, a variable is
            unknown, or the probabilities cannot be computed, see
            ``Model.posterior``.
        NotImplementedError: if there is no density.

    Example usage:

    ```pycon

    >>> from startorch.datasets.bayes import bayes_accuracy
    >>> from startorch.datasets.tabular import BlobsClassification
    >>> dataset = BlobsClassification([[0.0], [20.0]])
    >>> bayes_accuracy(dataset, "target", observed=("feature",), num_examples=100, rng=1)
    1.0

    ```
    """
    validate_int(num_examples, name="num_examples")
    validate_ge(num_examples, 1, name="num_examples")
    unknown = [name for name in (target, *observed) if name not in model.variable_names]
    if unknown:
        msg = f"Unknown variables: {unknown} (available: {list(model.variable_names)})"
        raise ValueError(msg)
    batch = model.sample(num_examples, rng=rng, keep="all")
    # the posterior is the one of the task of the sample
    given = [*observed, *(name for name, var in model.graph.schema.items() if var.shared)]
    probabilities = model.posterior(target, {name: batch[name] for name in given})
    return probabilities.max(dim=-1).values.mean().item()
