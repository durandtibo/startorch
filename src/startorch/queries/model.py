r"""Contain the object that answers the queries of the models."""

from __future__ import annotations

__all__ = ["ModelQueries"]

from startorch.queries.condition import condition
from startorch.queries.density import log_prob, resample
from startorch.queries.effects import effect
from startorch.queries.filtering import filter_values
from startorch.queries.posterior import posterior


class ModelQueries:
    r"""Implement ``startorch.core.density.Queries``: the functions of
    ``startorch.queries`` that the methods of ``Model`` call.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> from startorch.queries import ModelQueries
    >>> ModelQueries().log_prob(Model({"x": Normal()}), {"x": torch.zeros(1)}, names=None)
    tensor([-0.9189])

    ```
    """

    log_prob = staticmethod(log_prob)
    resample = staticmethod(resample)
    posterior = staticmethod(posterior)
    condition = staticmethod(condition)
    effect = staticmethod(effect)
    filter = staticmethod(filter_values)
