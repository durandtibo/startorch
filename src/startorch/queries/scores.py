r"""Contain the scores of an oracle, which knows the model: the best
ones that a prediction of the targets can reach on average."""

from __future__ import annotations

__all__ = ["bayes_accuracy", "find_role", "oracle_crps", "oracle_log_score"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge, validate_int

from startorch.core.stream import Stream
from startorch.utils.scores import crps

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.model import Model


def find_role(model: Model, role: str) -> tuple[str, ...]:
    r"""Find the variables that have a role.

    Args:
        model: The model.
        role: ``'input'``, ``'target'`` or ``'latent'``.

    Returns:
        The names of the variables.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> from startorch.queries.scores import find_role
    >>> model = Model({"x": Normal(), "y": Normal("x")}, roles={"y": "target"})
    >>> find_role(model, "target")
    ('y',)

    ```
    """
    return tuple(name for name, var in model.graph.schema.items() if var.role == role)


def bayes_accuracy(
    model: Model,
    *,
    target: str | None = None,
    observed: Sequence[str] | None = None,
    num_examples: int = 10000,
    rng: torch.Generator | int | None = None,
) -> float:
    r"""Estimate the best accuracy that a classifier of the target can
    have from the values of the inputs.

    It is the mean, over sampled examples, of the probability of the most
    likely category, see ``Model.posterior``. For a target with several
    components, such as several labels, it is the accuracy averaged over
    the components.

    Args:
        model: The model.
        target: The name of the variable to predict, with categories.
            ``None`` means the only variable with the role ``'target'``.
        observed: The names of the variables that the classifier reads.
            ``None`` means the variables with the role ``'input'``.
        num_examples: The number of sampled examples, at least 1.
        rng: The source of randomness, see ``Model.sample``.

    Returns:
        The accuracy.

    Raises:
        TypeError: if ``num_examples`` is not an integer.
        ValueError: if ``num_examples`` is lower than 1, a variable is
            unknown, there is nothing to predict from, ``target`` is ``None`` and the model has not exactly
            one target, or the probabilities cannot be computed, see
            ``Model.posterior``.
        NotImplementedError: if there is no density.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import blobs_classification
    >>> from startorch.queries import bayes_accuracy
    >>> dataset = blobs_classification([[0.0], [20.0]])
    >>> bayes_accuracy(dataset, num_examples=100, rng=1)
    1.0

    ```
    """
    _check_num_examples(num_examples)
    if target is None:
        targets = find_role(model, "target")
        if len(targets) != 1:
            msg = f"The model has to have one target (received {list(targets)}): give `target`"
            raise ValueError(msg)
        target = targets[0]
    if observed is None:
        observed = find_role(model, "input")
    model.graph.check_names([target, *observed])
    # the posterior is the one of the task of the sample
    shared = [name for name, var in model.graph.schema.items() if var.shared]
    given = [*observed, *shared]
    if not given:
        msg = "There is nothing to predict from: the model has no input, see `observed`"
        raise ValueError(msg)
    batch = model.sample(num_examples, rng=rng, keep="all")
    probabilities = model.posterior(target, {name: batch[name] for name in given})
    return probabilities.max(dim=-1).values.mean().item()


def oracle_log_score(
    model: Model,
    *,
    num_examples: int = 10000,
    rng: torch.Generator | int | None = None,
) -> float:
    r"""Estimate the log score of an oracle, which knows the model and
    the latent variables of each example: the mean of minus the log
    density of the targets. Lower is better.

    Args:
        model: The model.
        num_examples: The number of sampled examples, at least 1.
        rng: The source of randomness, see ``Model.sample``.

    Returns:
        The score, summed over the targets.

    Raises:
        TypeError: if ``num_examples`` is not an integer.
        ValueError: if ``num_examples`` is lower than 1 or the model has
            no target.
        NotImplementedError: if there is no density.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> from startorch.queries import oracle_log_score
    >>> model = Model({"x": Normal(), "y": Normal("x", 0.5)}, roles={"y": "target"})
    >>> round(oracle_log_score(model, rng=1), 1)
    0.7

    ```
    """
    _check_num_examples(num_examples)
    targets = _find_targets(model)
    batch = model.sample(num_examples, rng=rng, keep="all")
    return -model.log_prob(batch, names=targets).mean().item()


def oracle_crps(
    model: Model,
    *,
    num_examples: int = 1000,
    num_samples: int = 100,
    rng: torch.Generator | int | None = None,
) -> float:
    r"""Estimate the continuous ranked probability score of an oracle,
    which knows the model and the latent variables of each example. Lower
    is better.

    Each target has to be a law, see ``Model.resample``.

    Args:
        model: The model.
        num_examples: The number of sampled examples, at least 1.
        num_samples: The number of draws of the prediction of each
            example, at least 1.
        rng: The source of randomness of the examples. The draws of the
            predictions are seeded from it.

    Returns:
        The score, averaged over the targets, the examples and the
            components.

    Raises:
        TypeError: if ``num_examples`` or ``num_samples`` is not an
            integer.
        ValueError: if ``num_examples`` or ``num_samples`` is lower than
            1 or the model has no target.
        NotImplementedError: if a target is not a law.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> from startorch.queries import oracle_crps
    >>> model = Model({"x": Normal(), "y": Normal("x", 0.5)}, roles={"y": "target"})
    >>> round(oracle_crps(model, rng=1), 1)
    0.3

    ```
    """
    _check_num_examples(num_examples)
    validate_int(num_samples, name="num_samples")
    validate_ge(num_samples, 1, name="num_samples")
    targets = _find_targets(model)
    stream = Stream.from_rng(rng)
    batch = model.sample(num_examples, rng=stream.child("examples"), keep="all")
    scores = []
    for name in targets:
        samples = model.resample(
            name, batch, num_samples=num_samples, rng=stream.child("draws").child(name)
        )
        scores.append(crps(samples, batch[name]).mean())
    return torch.stack(scores).mean().item()


def _check_num_examples(num_examples: int) -> None:
    r"""Check a number of examples.

    Args:
        num_examples: The number of examples.

    Raises:
        TypeError: if it is not an integer.
        ValueError: if it is lower than 1.
    """
    validate_int(num_examples, name="num_examples")
    validate_ge(num_examples, 1, name="num_examples")


def _find_targets(model: Model) -> tuple[str, ...]:
    r"""Find the targets of a model.

    Args:
        model: The model.

    Returns:
        The names of the targets.

    Raises:
        ValueError: if there is none.
    """
    targets = find_role(model, "target")
    if not targets:
        msg = "The model has no variable with the role 'target', see `roles` of `Model`"
        raise ValueError(msg)
    return targets
